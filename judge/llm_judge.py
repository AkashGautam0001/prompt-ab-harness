import re, logging, asyncio
from typing import Optional
import anthropic
from core.models import Run, Evaluation, ExperimentConfig, make_evaluation, make_id

logger = logging.getLogger(__name__)

JUDGE_SYSTEM = """You are an expert, impartial evaluator of AI responses.
Score responses on given criteria. Think step-by-step before scoring.
Never let response order influence your scores. Be consistent."""

def build_single_judge_prompt(task_input, response, criteria, expected_output=None):
    exp = f"\n<expected_output>\n{expected_output}\n</expected_output>\n" if expected_output else ""
    clist = "\n".join(f"- {c}: rate 0-10" for c in criteria)
    xtags = "\n".join(f"  <{c}>score_0_to_10</{c}>" for c in criteria)
    return f"""Evaluate this AI response for the given task.
<task>{task_input}</task>{exp}
<response_to_evaluate>{response}</response_to_evaluate>
<criteria>{clist}\n- overall: rate 0-10</criteria>
Respond EXACTLY:
<evaluation>
  <thinking>step-by-step analysis</thinking>
  <criteria_scores>
{xtags}
    <overall>score_0_to_10</overall>
  </criteria_scores>
  <final_score>score_0_to_10</final_score>
  <reasoning>one paragraph</reasoning>
</evaluation>"""

def build_comparative_judge_prompt(task_input, response_a, response_b, criteria, expected_output=None):
    exp = f"\n<expected_output>\n{expected_output}\n</expected_output>\n" if expected_output else ""
    clist = "\n".join(f"- {c}: rate 0-10 each" for c in criteria)
    xtags = "\n".join(f"    <{c}>score</{c}>" for c in criteria)
    return f"""Evaluate TWO responses INDEPENDENTLY. Do NOT let order influence scores.
<task>{task_input}</task>{exp}
<response_alpha>{response_a}</response_alpha>
<response_beta>{response_b}</response_beta>
<criteria>{clist}</criteria>
Respond EXACTLY:
<evaluation>
  <thinking>comparative analysis</thinking>
  <response_alpha_scores>
{xtags}
    <overall>score</overall>
  </response_alpha_scores>
  <response_beta_scores>
{xtags}
    <overall>score</overall>
  </response_beta_scores>
</evaluation>"""

def response_text(response) -> str:
    """Join the text blocks of a Messages API response.

    The first content block is not always text (e.g. a thinking block), and
    content can be empty, so never index content[0] directly.
    Raises ValueError when the response carries no text at all.
    """
    parts = [b.text for b in (response.content or []) if getattr(b, "type", None) == "text"]
    if not parts:
        raise ValueError(
            f"Response contained no text blocks (stop_reason={getattr(response, 'stop_reason', None)})"
        )
    return "".join(parts)

def _extract_tag(text, tag):
    m = re.search(rf"<{re.escape(tag)}>\s*(.*?)\s*</{re.escape(tag)}>", text, re.DOTALL|re.IGNORECASE)
    return m.group(1).strip() if m else None

def _extract_score(text, tag):
    raw = _extract_tag(text, tag)
    if raw is None: return 5.0
    m = re.search(r"(-?\d+(?:\.\d+)?)", raw)
    if not m: return 5.0
    return max(0.0, min(10.0, float(m.group(1))))

def _parse_single_evaluation(text, criteria):
    block = _extract_tag(text, "evaluation") or text
    reasoning = _extract_tag(block, "reasoning") or _extract_tag(block, "thinking") or ""
    final_score = _extract_score(block, "final_score")
    if final_score == 5.0:
        final_score = _extract_score(block, "overall")
    crit_section = _extract_tag(block, "criteria_scores") or block
    crit_scores = {c: _extract_score(crit_section, c) for c in criteria}
    crit_scores["overall"] = final_score
    return final_score, reasoning, crit_scores

def _parse_comparative_evaluation(text, criteria):
    block = _extract_tag(text, "evaluation") or text
    reasoning = _extract_tag(block, "thinking") or ""
    def get_scores(section_tag):
        section = _extract_tag(block, section_tag) or block
        scores = {c: _extract_score(section, c) for c in criteria}
        scores["overall"] = _extract_score(section, "overall")
        return scores
    return get_scores("response_alpha_scores"), get_scores("response_beta_scores"), reasoning

class LLMJudge:
    def __init__(self, client: anthropic.AsyncAnthropic, config: ExperimentConfig):
        self.client = client; self.config = config
        self._eval_count = 0; self._bias_corrections = 0

    async def score_run(self, run: Run, task_input: str, expected_output=None) -> Evaluation:
        if not run.response or not run.response.strip():
            return self._zero_eval(run)
        score, reasoning, crit = await self._judge_single(task_input, run.response, expected_output)
        self._eval_count += 1
        return make_evaluation(run.id, run.experiment_id, run.variant_id, run.task_id,
                               score, reasoning, crit, self.config.judge_model)

    async def score_pair_with_bias_correction(self, run_a, run_b, task_input, expected_output=None):
        a1, b1, r1 = await self._judge_comparative(task_input, run_a.response, run_b.response, expected_output)
        b2, a2, r2 = await self._judge_comparative(task_input, run_b.response, run_a.response, expected_output)
        self._bias_corrections += 1
        a_final = (a1["overall"] + a2["overall"]) / 2
        b_final = (b1["overall"] + b2["overall"]) / 2
        combined = f"[Round 1] {r1}\n[Round 2 swapped] {r2}"
        a_crit = {k: (a1.get(k,5) + a2.get(k,5))/2 for k in self.config.scoring_criteria}
        b_crit = {k: (b1.get(k,5) + b2.get(k,5))/2 for k in self.config.scoring_criteria}
        ev_a = make_evaluation(run_a.id, run_a.experiment_id, run_a.variant_id, run_a.task_id,
                               a_final, combined, a_crit, self.config.judge_model)
        ev_a.position_a_score = a1["overall"]; ev_a.position_b_score = a2["overall"]; ev_a.bias_corrected = True
        ev_b = make_evaluation(run_b.id, run_b.experiment_id, run_b.variant_id, run_b.task_id,
                               b_final, combined, b_crit, self.config.judge_model)
        ev_b.position_a_score = b1["overall"]; ev_b.position_b_score = b2["overall"]; ev_b.bias_corrected = True
        return ev_a, ev_b

    async def _judge_single(self, task_input, response, expected_output=None):
        prompt = build_single_judge_prompt(task_input, response, self.config.scoring_criteria, expected_output)
        text = await self._call_judge(prompt)
        return _parse_single_evaluation(text, self.config.scoring_criteria)

    async def _judge_comparative(self, task_input, response_a, response_b, expected_output=None):
        prompt = build_comparative_judge_prompt(task_input, response_a, response_b, self.config.scoring_criteria, expected_output)
        text = await self._call_judge(prompt)
        return _parse_comparative_evaluation(text, self.config.scoring_criteria)

    async def _call_judge(self, prompt):
        for attempt in range(3):
            try:
                resp = await self.client.messages.create(
                    model=self.config.judge_model, max_tokens=1500,
                    temperature=self.config.judge_temperature,
                    system=JUDGE_SYSTEM,
                    messages=[{"role":"user","content":prompt}])
                return response_text(resp)
            except anthropic.RateLimitError:
                await asyncio.sleep(2**attempt)
            except Exception as e:
                if attempt == 2: return f"<evaluation><final_score>5</final_score><reasoning>Error: {e}</reasoning></evaluation>"
                await asyncio.sleep(1)
        return "<evaluation><final_score>5</final_score><reasoning>All retries failed</reasoning></evaluation>"

    def _zero_eval(self, run):
        return make_evaluation(run.id, run.experiment_id, run.variant_id, run.task_id,
                               0.0, "Empty or failed run", {c:0.0 for c in self.config.scoring_criteria},
                               self.config.judge_model)

    @property
    def stats(self): return {"evaluations_made":self._eval_count,"bias_corrections":self._bias_corrections}
