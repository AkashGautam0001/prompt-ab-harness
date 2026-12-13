import uuid, time
from prompt_ab_harness.core import pricing
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class ExperimentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


class RunStatus(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class EvaluationStatus(str, Enum):
    COMPLETED = "completed"   # the judge produced a real score
    FAILED = "failed"         # judging failed; the score is meaningless and excluded from statistics


class WinReason(str, Enum):
    HIGHER_SCORE = "higher_mean_score"
    BETTER_CONSISTENCY = "lower_variance"
    MORE_WINS = "more_head_to_head_wins"
    STATISTICAL_TIE = "statistical_tie"


@dataclass
class Variant:
    id: str
    name: str
    template: str
    system_prompt: Optional[str] = None
    description: str = ""
    model: str = "claude-haiku-4-5-20251001"
    # No temperature: the current API version (2026-10-21) rejects temperature,
    # top_p and top_k on every model, so requests use the default sampling.
    max_tokens: int = 1024
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def render(self, task_input: str, **kwargs) -> str:
        result = self.template.replace("{{task}}", task_input)
        for k, v in kwargs.items():
            result = result.replace(f"{{{{{k}}}}}", str(v))
        return result

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "template": self.template,
            "system_prompt": self.system_prompt,
            "description": self.description,
            "model": self.model,
            "max_tokens": self.max_tokens,
        }


@dataclass
class Task:
    id: str
    input: str
    expected_output: Optional[str] = None
    category: str = "general"
    weight: float = 1.0
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "id": self.id,
            "input": self.input,
            "expected_output": self.expected_output,
            "category": self.category,
            "weight": self.weight,
        }


@dataclass
class Run:
    id: str
    experiment_id: str
    variant_id: str
    task_id: str
    repeat_index: int
    prompt_rendered: str
    model: str = ""
    response: str = ""
    status: RunStatus = RunStatus.PENDING
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error: str = ""
    attempts: int = 0              # how many times the API was called for this run
    created_at: float = field(default_factory=time.time)
    completed_at: float = 0.0

    @property
    def total_tokens(self):
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self):
        if not self.input_tokens and not self.output_tokens:
            return 0.0
        return pricing.cost_usd(self.model, self.input_tokens, self.output_tokens)

    def to_dict(self):
        return {
            "id": self.id,
            "experiment_id": self.experiment_id,
            "variant_id": self.variant_id,
            "task_id": self.task_id,
            "repeat_index": self.repeat_index,
            "prompt_rendered": self.prompt_rendered,
            "model": self.model,
            "response": self.response,
            "status": self.status.value,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "error": self.error,
            "attempts": self.attempts,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


@dataclass
class Evaluation:
    id: str
    run_id: str
    experiment_id: str
    variant_id: str
    task_id: str
    score: float
    reasoning: str
    criteria_scores: dict
    judge_model: str = "claude-haiku-4-5-20251001"
    position_a_score: float = 0.0
    position_b_score: float = 0.0
    bias_corrected: bool = False
    status: EvaluationStatus = EvaluationStatus.COMPLETED
    error: str = ""
    created_at: float = field(default_factory=time.time)

    @property
    def debiased_score(self):
        if self.bias_corrected and self.position_a_score and self.position_b_score:
            return (self.position_a_score + self.position_b_score) / 2
        return self.score

    def to_dict(self):
        return {
            "id": self.id,
            "run_id": self.run_id,
            "experiment_id": self.experiment_id,
            "variant_id": self.variant_id,
            "task_id": self.task_id,
            "score": self.score,
            "debiased_score": self.debiased_score,
            "reasoning": self.reasoning,
            "criteria_scores": self.criteria_scores,
            "judge_model": self.judge_model,
            "bias_corrected": self.bias_corrected,
            "status": self.status.value,
            "error": self.error,
        }


@dataclass
class VariantResult:
    variant_id: str
    variant_name: str
    run_count: int
    scores: list
    mean_score: float
    std_score: float
    median_score: float
    min_score: float
    max_score: float
    confidence_interval: tuple
    win_rate: float
    total_cost_usd: float
    total_tokens: int
    avg_latency_ms: float
    failure_count: int
    category_scores: dict
    criteria_means: dict
    # task_id -> mean score over that task's repeats: the unit of analysis
    task_means: dict = field(default_factory=dict)

    @property
    def task_count(self):
        return len(self.task_means)

    @property
    def is_reliable(self):
        # Repeats of one task are not independent evidence: count tasks.
        return self.task_count >= 5

    def to_dict(self):
        return {
            "variant_id": self.variant_id,
            "variant_name": self.variant_name,
            "run_count": self.run_count,
            "task_count": self.task_count,
            "mean_score": round(self.mean_score, 3),
            "std_score": round(self.std_score, 3),
            "median_score": round(self.median_score, 3),
            "min_score": round(self.min_score, 3),
            "max_score": round(self.max_score, 3),
            "confidence_interval": [round(x, 3) for x in self.confidence_interval],
            "win_rate": round(self.win_rate, 3),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_tokens": self.total_tokens,
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "failure_count": self.failure_count,
            "is_reliable": self.is_reliable,
            "category_scores": {
                k: round(v, 3) for k, v in self.category_scores.items()
            },
            "criteria_means": {k: round(v, 3) for k, v in self.criteria_means.items()},
        }


@dataclass
class ExperimentConfig:
    name: str
    description: str = ""
    repeats_per_task: int = 3
    judge_model: str = "claude-haiku-4-5-20251001"
    correct_position_bias: bool = True
    max_concurrent_runs: int = 5
    scoring_criteria: list = field(
        default_factory=lambda: ["accuracy", "completeness", "clarity", "conciseness"]
    )
    budget_usd: Optional[float] = None
    task_timeout_seconds: float = 60.0      # per API request (the SDK retries timeouts too)
    max_api_retries: int = 2                # SDK retries per call: 429, 5xx, timeouts, connection errors
    max_run_attempts: int = 3               # cap on re-running a failed run via resume(retry_failed=True)

    @classmethod
    def from_dict(cls, data: dict) -> "ExperimentConfig":
        """Rebuild a stored config; keys from older or newer versions are ignored."""
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "repeats_per_task": self.repeats_per_task,
            "judge_model": self.judge_model,
            "correct_position_bias": self.correct_position_bias,
            "max_concurrent_runs": self.max_concurrent_runs,
            "scoring_criteria": self.scoring_criteria,
            "budget_usd": self.budget_usd,
            "task_timeout_seconds": self.task_timeout_seconds,
            "max_api_retries": self.max_api_retries,
            "max_run_attempts": self.max_run_attempts,
        }


def make_id(prefix=""):
    short = str(uuid.uuid4())[:8]
    return f"{prefix}_{short}" if prefix else short


def make_variant(name, template, **kw):
    return Variant(id=make_id("var"), name=name, template=template, **kw)


def make_task(input_text, **kw):
    return Task(id=make_id("task"), input=input_text, **kw)


def make_run(experiment_id, variant_id, task_id, repeat_index, prompt_rendered, model=""):
    return Run(
        id=make_id("run"),
        experiment_id=experiment_id,
        variant_id=variant_id,
        task_id=task_id,
        repeat_index=repeat_index,
        prompt_rendered=prompt_rendered,
        model=model,
    )


def make_evaluation(
    run_id,
    experiment_id,
    variant_id,
    task_id,
    score,
    reasoning,
    criteria_scores,
    judge_model,
    status=EvaluationStatus.COMPLETED,
    error="",
):
    return Evaluation(
        id=make_id("eval"),
        run_id=run_id,
        experiment_id=experiment_id,
        variant_id=variant_id,
        task_id=task_id,
        score=score,
        reasoning=reasoning,
        criteria_scores=criteria_scores,
        judge_model=judge_model,
        status=EvaluationStatus(status),
        error=error,
    )
