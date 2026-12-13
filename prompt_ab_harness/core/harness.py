"""
core/harness.py — The Public API
══════════════════════════════════
This is the ONE file your users interact with.
Everything else is implementation detail.

ENGINEER PRINCIPLE: "Design the interface first."
A clean API hides complexity. Users shouldn't need to know about
Database, Executor, LLMJudge, or ExperimentAnalyser.
They just need: add variants → add tasks → run → see results.

USAGE (the entire API):
  harness = ABTestHarness.create("My Experiment")
  harness.add_variant("concise",  "Answer in one sentence: {{task}}")
  harness.add_variant("detailed", "Think step by step, then answer: {{task}}")
  harness.add_tasks(["What is Python?", "Explain async/await"])
  results = harness.run()
  results.print_report()
  results.export_json("results.json")

CONTINUING A SAVED EXPERIMENT (budget reached, interrupted, failures fixed):
  harness = ABTestHarness.load("exp_abc12345", budget_usd=5.0)
  results = harness.resume(retry_failed=True)
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import anthropic

from prompt_ab_harness.core.models import (
    Variant, Task, ExperimentConfig, VariantResult, WinReason,
    make_variant, make_task, make_id
)
from prompt_ab_harness.storage.database import Database
from prompt_ab_harness.runner.executor import ExperimentExecutor
from prompt_ab_harness.judge.llm_judge import LLMJudge
from prompt_ab_harness.analysis.stats import ExperimentAnalyser

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT RESULTS — What the user gets back
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ExperimentResults:
    """
    The complete results of an A/B test.
    Provides methods to display, export, and compare results.
    """
    experiment_id: str
    experiment_name: str
    variant_results: list[VariantResult]
    winner: Optional[VariantResult]
    winner_reason: WinReason
    analysis: dict
    raw_report: dict

    def print_report(self):
        """Pretty-print the results to the terminal."""
        from prompt_ab_harness.cli.display import print_experiment_report
        print_experiment_report(self)

    def export_json(self, path: str = ""):
        """Export complete results to JSON."""
        out_path = path or f"ab_results_{self.experiment_id}.json"
        with open(out_path, "w") as f:
            json.dump(self.raw_report, f, indent=2)
        print(f"Results exported to: {out_path}")
        return out_path

    def export_csv(self, path: str = "") -> str:
        """Export variant summary to CSV for spreadsheet analysis."""
        import csv
        out_path = path or f"ab_results_{self.experiment_id}.csv"
        with open(out_path, "w", newline="") as f:
            if not self.variant_results:
                return out_path
            writer = csv.DictWriter(f, fieldnames=self.variant_results[0].to_dict().keys())
            writer.writeheader()
            for r in self.variant_results:
                writer.writerow(r.to_dict())
        print(f"CSV exported to: {out_path}")
        return out_path

    def get_winner_name(self) -> Optional[str]:
        return self.winner.variant_name if self.winner else None

    def is_conclusive(self) -> bool:
        """True if the experiment produced a clear winner."""
        return self.winner_reason != WinReason.STATISTICAL_TIE

    def head_to_head_table(self) -> list[dict]:
        """Return rows for a head-to-head comparison table."""
        rows = []
        for r in self.variant_results:
            rows.append({
                "variant": r.variant_name,
                "mean_score": round(r.mean_score, 2),
                "std": round(r.std_score, 2),
                "ci_95": f"[{r.confidence_interval[0]:.2f}, {r.confidence_interval[1]:.2f}]",
                "win_rate": f"{r.win_rate:.0%}",
                "runs": r.run_count,
                "tokens": r.total_tokens,
            })
        return rows


# ─────────────────────────────────────────────────────────────────────────────
# MAIN HARNESS CLASS
# ─────────────────────────────────────────────────────────────────────────────

class ABTestHarness:
    """
    The main entry point for running prompt A/B tests.

    Orchestrates: variants → tasks → runs → evaluations → statistics → report

    THREAD SAFETY: Not thread-safe. Create one harness per experiment.
    Use separate harness instances for separate experiments.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        db_path: str = "prompt_ab.db",
        api_key: Optional[str] = None,
        _existing_id: Optional[str] = None,   # set by load(); don't pass it yourself
    ):
        self.config = config
        self.experiment_id = _existing_id or make_id("exp")
        self._variants: list[Variant] = []
        self._tasks: list[Task] = []

        # Infrastructure
        self.db = Database(db_path)
        self._api_key = api_key
        # The SDK retries 429, 5xx, timeouts and connection errors on its own.
        client_kwargs = {"max_retries": config.max_api_retries}
        if api_key:
            client_kwargs["api_key"] = api_key
        self._client = anthropic.AsyncAnthropic(**client_kwargs)
        self._analyser = ExperimentAnalyser(self.db)

        if _existing_id is None:
            # Persist the experiment record
            self.db.save_experiment(self.experiment_id, config)
            logger.info(f"[Harness] Created experiment {self.experiment_id}: {config.name}")

    _KEEP = object()   # sentinel: "leave the stored budget as it is"

    @classmethod
    def load(
        cls,
        experiment_id: str,
        db_path: str = "prompt_ab.db",
        api_key: Optional[str] = None,
        budget_usd=_KEEP,
    ) -> "ABTestHarness":
        """
        Reopen a saved experiment, with its config, variants and tasks, to
        resume or re-analyse it. Pass budget_usd to change the budget (it is a
        total for the whole experiment, including what was already spent;
        None removes it). Variants and tasks cannot be changed: that would
        make old and new runs incomparable — create a new experiment instead.
        """
        db = Database(db_path)
        exp = db.get_experiment(experiment_id)
        if not exp:
            raise ValueError(f"Experiment not found: {experiment_id}")
        config = ExperimentConfig.from_dict(json.loads(exp["config_json"]))
        if budget_usd is not cls._KEEP:
            config.budget_usd = budget_usd
            db.update_experiment_config(experiment_id, config)

        harness = cls(config=config, db_path=db_path, api_key=api_key, _existing_id=experiment_id)
        harness._variants = db.get_variants(experiment_id)
        harness._tasks = db.get_tasks(experiment_id)
        logger.info(f"[Harness] Loaded experiment {experiment_id}: {config.name} "
                    f"({len(harness._variants)} variants, {len(harness._tasks)} tasks, status={exp['status']})")
        return harness

    @classmethod
    def create(
        cls,
        name: str,
        description: str = "",
        repeats: int = 3,
        judge_model: str = "claude-haiku-4-5-20251001",
        correct_bias: bool = True,
        max_concurrent: int = 5,
        criteria: Optional[list[str]] = None,
        budget_usd: Optional[float] = None,
        db_path: str = "prompt_ab.db",
        api_key: Optional[str] = None,
    ) -> "ABTestHarness":
        """
        Factory method with sensible defaults.
        WHY factory: __init__ with 15 params is a code smell.
        A named factory is explicit and easy to read.
        """
        config = ExperimentConfig(
            name=name,
            description=description,
            repeats_per_task=repeats,
            judge_model=judge_model,
            correct_position_bias=correct_bias,
            max_concurrent_runs=max_concurrent,
            scoring_criteria=criteria or ["accuracy", "completeness", "clarity", "conciseness"],
            budget_usd=budget_usd,
        )
        return cls(config=config, db_path=db_path, api_key=api_key)

    # ── VARIANT MANAGEMENT ────────────────────────────────────────────────────

    def add_variant(
        self,
        name: str,
        template: str,
        system_prompt: Optional[str] = None,
        model: str = "claude-haiku-4-5-20251001",
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        description: str = "",
    ) -> "ABTestHarness":
        """
        Add a prompt variant to test.

        temperature is accepted for backward compatibility but ignored: the
        current Anthropic API rejects it, so every request uses the default.

        Returns self for method chaining:
          harness.add_variant("A", "...").add_variant("B", "...").add_tasks(...)
        """
        variant = make_variant(
            name=name,
            template=template,
            system_prompt=system_prompt,
            model=model,
            max_tokens=max_tokens,
            description=description,
        )
        if temperature is not None:
            logger.warning(f"[Harness] Variant '{name}': temperature={temperature} is ignored; "
                           f"the Anthropic API no longer accepts it (default sampling is used)")
        self._variants.append(variant)
        self.db.save_variant(variant, self.experiment_id)
        logger.info(f"[Harness] Added variant '{name}' ({variant.id})")
        return self

    # ── TASK MANAGEMENT ───────────────────────────────────────────────────────

    def add_task(
        self,
        input_text: str,
        expected_output: Optional[str] = None,
        category: str = "general",
        weight: float = 1.0,
    ) -> "ABTestHarness":
        """Add a single test task. Returns self for chaining."""
        task = make_task(
            input_text=input_text,
            expected_output=expected_output,
            category=category,
            weight=weight,
        )
        self._tasks.append(task)
        self.db.save_task(task, self.experiment_id)
        return self

    def add_tasks(
        self,
        inputs: list[str],
        category: str = "general",
        expected_outputs: Optional[list[str]] = None,
    ) -> "ABTestHarness":
        """
        Add multiple tasks at once. Returns self for chaining.
        expected_outputs must match inputs length if provided.
        """
        for i, inp in enumerate(inputs):
            expected = expected_outputs[i] if expected_outputs and i < len(expected_outputs) else None
            self.add_task(inp, expected_output=expected, category=category)
        logger.info(f"[Harness] Added {len(inputs)} tasks (category={category})")
        return self

    def add_tasks_from_file(self, path: str, category: str = "general") -> "ABTestHarness":
        """
        Load tasks from a text file (one task per line) or JSON.
        Supports: .txt (one per line), .json (list of strings or dicts)
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Task file not found: {path}")

        if p.suffix == ".json":
            with open(p) as f:
                data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, str):
                        self.add_task(item, category=category)
                    elif isinstance(item, dict):
                        self.add_task(
                            item["input"],
                            expected_output=item.get("expected_output"),
                            category=item.get("category", category),
                        )
        else:
            with open(p) as f:
                lines = [l.strip() for l in f.readlines() if l.strip()]
            for line in lines:
                self.add_task(line, category=category)

        logger.info(f"[Harness] Loaded tasks from {path}")
        return self

    # ── RUNNING ───────────────────────────────────────────────────────────────

    def resume(self, retry_failed: bool = False, show_progress: bool = True) -> "ExperimentResults":
        """
        Continue a saved experiment: run what is still pending and judge every
        run that has no real score. Nothing already done is paid for again.

        retry_failed=True also re-runs failed runs (e.g. after fixing a bad
        model name), each at most config.max_run_attempts times in total.
        """
        return asyncio.run(self.aresume(retry_failed=retry_failed, show_progress=show_progress))

    async def aresume(self, retry_failed: bool = False, show_progress: bool = True) -> "ExperimentResults":
        if retry_failed:
            reset, left = await asyncio.to_thread(
                self.db.reset_failed_runs, self.experiment_id, self.config.max_run_attempts)
            logger.info(f"[Harness] Retrying {reset} failed run(s)"
                        + (f"; {left} reached max_run_attempts={self.config.max_run_attempts} "
                           f"and stay failed" if left else ""))
        return await self.arun(show_progress=show_progress)

    def run(self, show_progress: bool = True) -> ExperimentResults:
        """
        Run the experiment synchronously.
        Wraps the async execution for convenience in scripts and notebooks.
        """
        return asyncio.run(self.arun(show_progress=show_progress))

    async def arun(self, show_progress: bool = True) -> ExperimentResults:
        """
        Run the experiment asynchronously.
        Use this in async contexts (FastAPI, Jupyter, etc.)
        """
        if not self._variants:
            raise ValueError("No variants added. Call add_variant() first.")
        if not self._tasks:
            raise ValueError("No tasks added. Call add_tasks() first.")
        if len(self._variants) < 2:
            raise ValueError("Need at least 2 variants for an A/B test.")

        logger.info(
            f"[Harness] Starting: {len(self._variants)} variants × "
            f"{len(self._tasks)} tasks × {self.config.repeats_per_task} repeats = "
            f"{len(self._variants) * len(self._tasks) * self.config.repeats_per_task} runs"
        )

        # Progress callback
        completed = [0]
        total = len(self._variants) * len(self._tasks) * self.config.repeats_per_task

        def on_progress(run, status):
            completed[0] += 1
            if show_progress and completed[0] % max(1, total // 10) == 0:
                pct = completed[0] / total * 100
                print(f"  Progress: {completed[0]}/{total} runs ({pct:.0f}%)", flush=True)

        # Execute
        executor = ExperimentExecutor(
            db=self.db,
            async_client=self._client,
            config=self.config,
            on_progress=on_progress if show_progress else None,
        )

        start = time.perf_counter()
        summary = await executor.execute(
            experiment_id=self.experiment_id,
            variants=self._variants,
            tasks=self._tasks,
        )
        elapsed = time.perf_counter() - start
        logger.info(f"[Harness] Execution done in {elapsed:.1f}s")

        # Analyse
        results = self._analyser.compute_results(self.experiment_id, self._variants)
        winner, reason, analysis_details = self._analyser.determine_winner(results)
        report = self._analyser.build_report(
            experiment_id=self.experiment_id,
            variants=self._variants,
            results=results,
            winner=winner,
            winner_reason=reason,
            analysis_details=analysis_details,
            config=self.config,
        )

        return ExperimentResults(
            experiment_id=self.experiment_id,
            experiment_name=self.config.name,
            variant_results=results,
            winner=winner,
            winner_reason=reason,
            analysis=analysis_details,
            raw_report=report,
        )

    def analyse_existing(self) -> ExperimentResults:
        """
        Re-analyse an already-completed experiment (no new API calls).
        Useful for re-running statistics after adding more tasks.
        """
        variants = self.db.get_variants(self.experiment_id)
        if not variants:
            raise ValueError("No variants found for this experiment")

        results = self._analyser.compute_results(self.experiment_id, variants)
        winner, reason, analysis_details = self._analyser.determine_winner(results)
        report = self._analyser.build_report(
            experiment_id=self.experiment_id,
            variants=variants,
            results=results,
            winner=winner,
            winner_reason=reason,
            analysis_details=analysis_details,
            config=self.config,
        )

        return ExperimentResults(
            experiment_id=self.experiment_id,
            experiment_name=self.config.name,
            variant_results=results,
            winner=winner,
            winner_reason=reason,
            analysis=analysis_details,
            raw_report=report,
        )

    def status(self) -> dict:
        """Quick status check — useful for monitoring long-running experiments."""
        total = len(self._variants) * len(self._tasks) * self.config.repeats_per_task
        completed = self.db.count_runs(self.experiment_id, status="completed")
        failed = self.db.count_runs(self.experiment_id, status="failed")
        return {
            "experiment_id": self.experiment_id,
            "name": self.config.name,
            "total_planned": total,
            "completed": completed,
            "failed": failed,
            "pending": total - completed - failed,
            "progress_pct": round(completed / max(total, 1) * 100, 1),
        }
