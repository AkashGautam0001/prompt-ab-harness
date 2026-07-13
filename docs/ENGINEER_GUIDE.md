# Prompt A/B Testing Harness — Engineer's Complete Guide
## How a Senior AI Engineer Thinks Before, During, and After Building This

---

## PART 1: HOW TO THINK BEFORE YOU WRITE ONE LINE OF CODE

This is the most important section. Most engineers jump straight to coding. Senior engineers spend 40% of their time thinking before they code.

### Step 1: Understand the Problem Deeply (Not Just Superficially)

**Surface understanding:** "Run two prompts, see which scores better."

**Deep understanding:** A system that treats prompts as *engineering artifacts* — with version control, reproducible evaluation, statistical validity, and explainable scoring. The goal isn't to find a winner; it's to *prove* a winner exists with enough confidence to act on it.

**The critical question:** What does "better" mean? Without defining it precisely, your results mean nothing.

```
Vague:   "Variant A is better"
Precise: "Variant A has a higher mean score (7.8 vs 6.9, 95% CI non-overlapping,
          Cohen's d = 0.71 — medium effect, win rate 80% across 10 tasks × 3 repeats)"
```

This forces you to build: scoring criteria, statistical aggregation, confidence intervals, and effect size — not just a raw mean.

---

### Step 2: List All Failure Modes BEFORE Building

This is the most underrated skill in engineering. When you know how something breaks, you build defences in from the start instead of patching them later.

| Failure Mode | Why It Happens | Solution Built |
|---|---|---|
| **Position bias** | LLM judges prefer whichever response appears first (~30% of cases) | Position swap trick: score A vs B, then B vs A, average results |
| **Single-sample noise** | LLMs are non-deterministic. One run ≠ ground truth | `repeats_per_task` config — run each variant N times |
| **Winner declared too early** | Small sample, wide CI, but you shipped anyway | Bootstrap CI check — only declare winner when CIs don't overlap |
| **Judge hallucination** | Judge invents scores not supported by the response | Force chain-of-thought reasoning BEFORE score, validate range |
| **Silent failures** | API timeout causes empty response, you score it 0 unfairly | Detect empty responses, return zero-eval without a judge call |
| **Lost work on crash** | 90 API calls done, crash on #91, all work lost | Create all Run records as PENDING first, skip completed on resume |
| **Thundering herd** | 90 simultaneous API calls → instant rate limit | Semaphore-controlled concurrency, configurable limit |
| **Budget overrun** | Test runs fine with 5 tasks, explodes with 500 | Token cost tracking + hard budget_usd limit |
| **Undebuggable errors** | "The judge was wrong" — but no log of what it received | Log every prompt, response, score, and reasoning to SQLite |
| **Stale results** | You run the same experiment again, forget old results exist | Persistent SQLite with experiment IDs, list/show/delete commands |

**Engineer rule:** For every feature you build, ask "How does this fail?" If you can't answer it, you don't understand the feature yet.

---

### Step 3: Define the Data Model First

Data models are the skeleton of the system. If you get them wrong, everything on top breaks.

```
Experiment → one A/B test (has config, variants, tasks)
Variant    → one prompt template (rendered with task before sending)
Task       → one test case (input + optional expected output + category)
Run        → one API call (variant × task × repeat_index)
Evaluation → one judge score for one run (score + reasoning + criteria)
VariantResult → aggregated stats for all runs of one variant
```

**Why define this first?** Because when you know your nouns (data), your verbs (functions) become obvious:
- `save_variant()` — because Variant exists
- `score_run()` — because Run and Evaluation exist
- `compute_results()` — because VariantResult exists

This is called "data-driven design" and it's why experienced engineers seem to code faster — they spend more time on the model and less time rewriting mismatched functions.

---

### Step 4: Design the Public API Before the Implementation

What does the caller see? This should be the first code you write. If it's not clean, the architecture is probably wrong.

```python
# This is what I designed BEFORE writing a single line of implementation:
harness = ABTestHarness.create("My Experiment")
harness.add_variant("concise",  "Be brief. {{task}}")
harness.add_variant("detailed", "Think step by step. {{task}}")
harness.add_tasks(["Q1", "Q2", "Q3"])
results = harness.run()
results.print_report()
results.winner         # → VariantResult
results.is_conclusive() # → bool
results.export_json()  # → path
```

If you can't write this in 10 lines, the abstraction is too complex.

**Engineer rule:** If the user of your API needs to understand your internals to use it correctly, your API is wrong. The user should never see `Database`, `ExperimentExecutor`, or `LLMJudge`.

---

### Step 5: Choose Architecture Based on Constraints

**Options considered:**

| Option | Speed | Complexity | Correctness |
|---|---|---|---|
| Sequential execution | Slow | Simple | Easy to debug |
| Full async (no limits) | Fast | Medium | Rate limit errors |
| Async with semaphore | Fast | Medium | ✅ Right balance |
| Threaded | Medium | High | Thread-safety issues |

**Decision:** Async with configurable semaphore (`max_concurrent_runs`).

**Reasoning:**
1. Runs are independent (no shared mutable state) → parallelism is safe
2. Semaphore prevents rate limit hammering
3. Can tune concurrency per use case (local dev: 2, production: 10)
4. Default to correct, make it fast second

---

### Step 6: Define Done Before You Start

Before writing code, write down what "done" looks like:

```
✅ Can run N prompt variants against M tasks
✅ LLM judge scores with chain-of-thought reasoning
✅ Position bias corrected via swap trick
✅ Bootstrap confidence intervals for all results
✅ Cohen's d effect size calculated
✅ Winner declared only when statistically justified
✅ All data logged to SQLite (resumable, queryable)
✅ Rich CLI report with winner highlighted
✅ JSON and CSV export
✅ 70+ tests passing without API key
✅ Configurable budget limit (hard stop)
✅ Resume interrupted experiments
✅ CLI commands: run, list, show, export, delete, quick
```

Write this list before coding. When all boxes are checked, stop. Don't add features that aren't on the list.

---

## PART 2: HOW THE SYSTEM IS BUILT (File by File)

### `core/models.py` — Data Models First

**Why written first:** Everything else depends on these shapes.

**Key decisions:**
- `Variant.render()` does template substitution with `{{task}}` not Python f-strings — safer, no code execution risk
- `Run.cost_usd` is a property, not a stored value — it's always derivable from tokens, never stale
- `Evaluation.debiased_score` is a property that averages position A and B scores — the bias correction is baked into the data model, not scattered in logic
- `ExperimentConfig` as a Pydantic-style dataclass — validates at creation, not mid-run

---

### `storage/database.py` — Persistence Layer

**Why SQLite not JSON files:**
- JSON files: not queryable, not atomic, not concurrent-safe
- SQLite: full SQL, ACID compliant, zero setup, portable

**Key decisions:**
- `WAL mode` (Write-Ahead Logging) — concurrent reads don't block writes
- `row_factory = sqlite3.Row` — access columns by name, not index
- Connection-per-operation — thread safe without a connection pool
- Indexes on `experiment_id`, `variant_id`, `status` — the columns we filter on most

**Resume capability:** All run records created as `PENDING` upfront. The executor skips any already `COMPLETED`. Restart after crash = continue from where you left off.

---

### `judge/llm_judge.py` — The Scoring Engine

**The position bias problem:**
Research shows LLM judges have "primacy bias" — they score the first response they see about 25-35% higher on average, regardless of actual quality. This is systematic, not random.

**The swap trick:**
```
Round 1: Judge sees A first → A_score_1 = 8.5, B_score_1 = 6.0
Round 2: Judge sees B first → B_score_2 = 7.5, A_score_2 = 7.0  ← notice: A dropped!
Final A = (8.5 + 7.0) / 2 = 7.75
Final B = (6.0 + 7.5) / 2 = 6.75
```
Position bias cancels out. The true quality difference remains.

**Why temperature=0 for the judge:**
The judge should be deterministic — same response should always score the same. Temperature=0 is greedy decoding: the highest-probability token is always chosen. No randomness.

**Why chain-of-thought before score:**
`Think → then score` dramatically reduces judge hallucination. The reasoning constrains the score. Without it, the model often outputs a score then invents a justification. With it, the justification comes first and forces honest scoring.

---

### `runner/executor.py` — Execution Engine

**Key pattern: Create all runs as PENDING first**
```python
# Step 1: Create all 90 run records as PENDING
all_runs = self._create_pending_runs(...)

# Step 2: Execute only PENDING runs (skip already COMPLETED)
await asyncio.gather(*[self._execute_run(r, ...) for r in pending_runs])
```
This gives you free resume capability. Every run that succeeded before the crash is already `COMPLETED` in the database. The next run skips them.

**Why asyncio.gather with a semaphore:**
```python
semaphore = asyncio.Semaphore(5)  # max 5 concurrent API calls

async def bounded_call(run):
    async with semaphore:  # waits if 5 are already running
        return await self._execute_run(run, ...)

await asyncio.gather(*[bounded_call(r) for r in runs])
```
`gather` fires all tasks immediately but each one waits for the semaphore before calling the API. At any moment, exactly `max_concurrent` calls are in flight.

---

### `analysis/stats.py` — Statistics Engine

**Why not just use mean score to pick the winner?**
Mean score alone is misleading with small samples:
```
Variant A: scores = [10, 10, 1, 1]  → mean = 5.5
Variant B: scores = [6, 6, 6, 6]    → mean = 6.0
Winner: B?  But A's variance is enormous — it works brilliantly sometimes, fails badly others.
```
Standard deviation, confidence intervals, and effect size together give the full picture.

**Bootstrap CI vs t-distribution:**
- t-distribution assumes normal data. LLM scores are bounded [0,10] and often skewed.
- Bootstrap makes no assumptions. It just resamples your data 1000 times and measures the spread.
- More honest for small, non-normal samples.

**Cohen's d for practical significance:**
Statistical significance ≠ practical significance. With 1000 samples, a 0.01 score difference can be "statistically significant" but practically meaningless. Cohen's d tells you if the effect is actually worth caring about:
- d < 0.2 → negligible (don't switch)
- d = 0.5 → medium (probably worth switching)
- d > 0.8 → large (definitely switch)

---

### `core/harness.py` — The Public API

**Factory method pattern:**
```python
# Bad: 15 parameters in __init__
harness = ABTestHarness(name, desc, repeats, judge_model, ...)

# Good: named factory with sensible defaults
harness = ABTestHarness.create("My Test")
harness = ABTestHarness.create("My Test", repeats=5, budget_usd=2.0)
```
Factory methods have names. Names explain intent. `ABTestHarness.create()` is clearer than `ABTestHarness()`.

**Why method chaining returns `self`:**
```python
harness.add_variant("A", "...").add_variant("B", "...").add_tasks([...]).run()
```
Each method returns `self`, enabling chaining. The setup reads like a sentence. This is the Builder pattern — configure an object incrementally before using it.

---

## PART 3: THE MINDSET SHIFTS THAT MAKE YOU SENIOR

### Shift 1: Think in Trade-offs, Not Solutions

There's no "best" architecture. There are trade-offs:

| Decision | Benefit | Cost |
|---|---|---|
| Async execution | 5× faster for large experiments | Harder to debug, need event loop |
| SQLite persistence | Queryable, resumable | File locking on concurrent writes |
| Bootstrap CI | No normality assumption | Slower than t-test (1000 resamples) |
| Bias correction | Unbiased scores | 2× judge API calls |
| LLM-as-judge | Scales infinitely | ~80% human correlation, not 100% |

Your job as an engineer is to choose the right trade-off for your context, not find the "perfect" solution.

---

### Shift 2: The Production Readiness Checklist

Before shipping any feature, answer these:

```
[ ] What happens when the API is down?          → retry with exponential backoff
[ ] What happens when we run out of budget?     → hard stop, report partial results
[ ] What happens if the process crashes?        → resume from PENDING runs
[ ] Can we debug problems after the fact?       → full SQLite log of all prompts/scores
[ ] Do we have enough statistical power?        → CI overlap check, min_samples guard
[ ] Are we measuring the right thing?           → custom scoring criteria per use case
[ ] Can someone else understand the results?    → Rich report with explanations
[ ] Can we export the data for further analysis? → JSON + CSV export
[ ] Does it work without my API key?            → 70+ unit tests, no API needed
```

If you can't check all these boxes, you're not done.

---

### Shift 3: Tests Are Documentation

Every test in `tests/test_all.py` is a statement about what the system should do:

```python
def test_debiased_score_averages_positions():
    ev.position_a_score = 6.0
    ev.position_b_score = 8.0
    ev.bias_corrected = True
    assert ev.debiased_score == 7.0
```

This test tells you: "When bias correction is enabled, the score is the average of both positions." That's more precise than any comment.

**Engineer rule:** If you can't write a test for it, you don't understand it yet.

---

### Shift 4: Name Things for What They Are, Not What They Do

```python
# Bad naming — describes implementation
def run_llm_call_with_retries()
def process_json_response()
class ResponseParsing()

# Good naming — describes intent
def complete()          # "complete a prompt"
def score_run()         # "score this run with the judge"
class LLMJudge          # "the thing that judges LLM responses"
class ExperimentResults # "the results of an experiment"
```

Names are the primary documentation. Code that reads like English requires no comments.

---

### Shift 5: The 80/20 of AI Engineering

80% of the value in AI systems comes from:
1. **Data quality** — garbage tasks = garbage results
2. **Scoring design** — vague criteria = meaningless scores
3. **Statistical validity** — no CI = no confidence in winner
4. **Observability** — no logs = can't debug
5. **Cost awareness** — no budget tracking = surprise bills

20% comes from:
- Model selection (Sonnet vs GPT-4 — more similar than you think)
- Prompt wording (important, but the harness is built to test this empirically!)
- Architecture complexity

**Invest in the 80% first.**

---

## PART 4: HOW TO RUN THIS PROJECT

### Setup
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
```

### Run Tests (No API Key Needed)
```bash
python -m pytest tests/test_all.py -v
```

### Quick Interactive Test
```bash
python -m cli.main quick
```

### Run from Config File
```bash
python -m cli.main run --config examples/style_comparison.json
```

### Programmatic Usage
```python
from core.harness import ABTestHarness

harness = ABTestHarness.create("My Test")
harness.add_variant("A", "Be concise: {{task}}")
harness.add_variant("B", "Think step by step: {{task}}")
harness.add_tasks(["What is Python?", "What is async?"])
results = harness.run()
results.print_report()
```

### View Past Experiments
```bash
python -m cli.main list
python -m cli.main show --id exp_abc12345
python -m cli.main export --id exp_abc12345 --format csv
```

---

## PART 5: WHAT TO BUILD NEXT

After mastering this system:

1. **Add streaming progress** — show live score updates as runs complete
2. **Multi-model comparison** — test GPT-4o vs Claude on the same prompts
3. **Automated task generation** — use an LLM to generate diverse test cases
4. **Prompt versioning** — track prompt changes over time like Git
5. **Web dashboard** — Flask/FastAPI front end for non-technical stakeholders
6. **Slack integration** — post results to a channel when experiments complete
7. **Statistical power calculator** — tell the user how many tasks they need before running
8. **Auto-refinement loop** — use the losing variant's failure patterns to improve it

Each of these is a week-long project that builds on this foundation.

---

*The code shows what. This document shows why. The why is what separates senior engineers from everyone else.*
