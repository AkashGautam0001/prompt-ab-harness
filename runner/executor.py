"""
runner/executor.py — Async Experiment Execution Engine
════════════════════════════════════════════════════════

WHY ASYNC HERE:
  An experiment with 3 variants × 10 tasks × 3 repeats = 90 LLM calls.
  Sequential: 90 × 2s = 3 minutes.
  Async with 5 concurrent: ~36 seconds.
  The semaphore prevents rate limit hammering.

ENGINEER PRINCIPLE: "Make it correct first, then make it fast."
  The async design is safe because each run is independent.
  Runs don't share mutable state — they only write to the database.
  When things don't share state, parallelism is safe.

RESUME CAPABILITY:
  If an experiment is interrupted (crash, Ctrl+C), pending runs stay
  in the database. The next run picks them up and continues.
  This is critical for expensive experiments — you don't want to
  pay for work you've already done.
"""

import asyncio
import time
import logging
from typing import Optional, Callable

import anthropic

from core.models import (
    Variant, Task, Run, Evaluation, ExperimentConfig,
    ExperimentStatus, RunStatus, make_run, make_id
)
from storage.database import Database
from judge.llm_judge import LLMJudge, response_text
from runner.budget import BudgetExceededError, CostTracker   # BudgetExceededError re-exported here

logger = logging.getLogger(__name__)


class ExperimentExecutor:
    """
    Executes all runs for an experiment, evaluates them with the judge,
    and persists everything to the database.

    FLOW PER TASK:
      1. For each variant, render the prompt
      2. Call the LLM (async, up to max_concurrent at once)
      3. Save the run result
      4. If bias_correction: score pairs of variants together
         Else: score each run independently
      5. Save each evaluation
      6. Check budget — stop early if exceeded
    """

    def __init__(
        self,
        db: Database,
        async_client: anthropic.AsyncAnthropic,
        config: ExperimentConfig,
        on_progress: Optional[Callable] = None,   # progress callback
    ):
        self.db = db
        self.client = async_client
        self.config = config
        self.on_progress = on_progress
        # One tracker for runs AND judge calls: the budget covers the whole experiment.
        self.costs = CostTracker(config.budget_usd)
        self._run_cost = 0.0
        self._completed_runs = 0
        self._failed_runs = 0
        self._budget_skipped_runs = 0
        self._budget_blocked_evals = 0

    async def execute(
        self,
        experiment_id: str,
        variants: list[Variant],
        tasks: list[Task],
    ) -> dict:
        """
        Run the full experiment. Returns a summary dict.

        DESIGN: Creates all run records FIRST (as pending),
        then executes them. This enables resume-on-crash:
        if we restart, we skip already-completed runs.

        The experiment always ends with a status that matches what happened:
        COMPLETED, PAUSED (budget reached or interrupted: pending runs remain)
        or FAILED (crashed, nothing completed, or the judge gave no scores).
        """
        judge = LLMJudge(self.client, self.config, cost_tracker=self.costs)
        self.db.update_experiment_status(experiment_id, ExperimentStatus.RUNNING)
        try:
            summary = await self._run_and_evaluate(experiment_id, variants, tasks, judge)
        except (asyncio.CancelledError, KeyboardInterrupt):
            self.db.update_experiment_status(
                experiment_id, ExperimentStatus.PAUSED,
                error="Interrupted; unfinished runs are still pending")
            raise
        except Exception as e:
            self.db.update_experiment_status(
                experiment_id, ExperimentStatus.FAILED, error=f"{type(e).__name__}: {e}"[:500])
            raise
        finally:
            if judge.cost_usd:
                self.db.add_judge_cost(experiment_id, judge.cost_usd)

        status, reason = self._final_status(experiment_id)
        self.db.update_experiment_status(experiment_id, status, error=reason)
        summary["status"] = status.value
        summary["status_reason"] = reason
        log = logger.info if status == ExperimentStatus.COMPLETED else logger.warning
        log(f"[Executor] Experiment {status.value}: {summary}")
        return summary

    async def _run_and_evaluate(self, experiment_id, variants, tasks, judge) -> dict:
        semaphore = asyncio.Semaphore(self.config.max_concurrent_runs)

        # Create all pending run records upfront
        all_runs = self._create_pending_runs(experiment_id, variants, tasks)
        total_runs = len(all_runs)
        logger.info(f"[Executor] {total_runs} runs planned "
                    f"({len(variants)} variants × {len(tasks)} tasks × {self.config.repeats_per_task} repeats)")

        variant_map = {v.id: v for v in variants}
        task_map = {t.id: t for t in tasks}

        # Execute all pending runs concurrently (bounded by semaphore)
        run_tasks = [
            self._execute_run(run, variant_map[run.variant_id], semaphore)
            for run in all_runs
            if run.status == RunStatus.PENDING
        ]
        results = await asyncio.gather(*run_tasks, return_exceptions=True)

        successful_runs = []
        for r in results:
            if isinstance(r, BudgetExceededError):
                self._budget_skipped_runs += 1     # never called: still pending in the DB
            elif isinstance(r, BaseException):
                logger.error(f"[Executor] run crashed outside its error handling: {r!r}")
            elif r.status == RunStatus.COMPLETED:
                successful_runs.append(r)
        if self._budget_skipped_runs:
            logger.warning(f"[Executor] budget reached: {self._budget_skipped_runs} run(s) not executed")
        logger.info(f"[Executor] {len(successful_runs)}/{total_runs} runs completed, starting evaluation")

        # Evaluate: group by task, then score
        if self.config.correct_position_bias and len(variants) == 2:
            # Optimal path: 2 variants, use bias-correction swap trick
            await self._evaluate_with_bias_correction(
                judge, successful_runs, task_map, variants
            )
        else:
            # General path: score each run independently
            await self._evaluate_independently(judge, successful_runs, task_map)

        failed_evals = judge.stats["evaluations_failed"]
        if failed_evals:
            logger.warning(f"[Executor] {failed_evals} evaluation(s) failed and are excluded "
                           f"from the results; see the 'error' column of the evaluations table")

        return {
            "total_runs": total_runs,
            "completed": self._completed_runs,
            "failed": self._failed_runs,
            "skipped_budget": self._budget_skipped_runs,
            "run_cost_usd": round(self._run_cost, 6),
            "judge_cost_usd": round(judge.cost_usd, 6),
            "total_cost_usd": round(self.costs.spent_usd, 6),
            "judge_stats": judge.stats,
        }

    def _final_status(self, experiment_id) -> tuple[ExperimentStatus, str]:
        """Decide the experiment status from what is actually in the database."""
        if self._budget_skipped_runs or self._budget_blocked_evals:
            return ExperimentStatus.PAUSED, (
                f"Budget ${self.config.budget_usd:.4f} reached: {self._budget_skipped_runs} run(s) "
                f"not executed (still pending), {self._budget_blocked_evals} evaluation(s) not judged. "
                f"Results so far cover only part of the experiment.")
        completed = self.db.count_runs(experiment_id, status=RunStatus.COMPLETED.value)
        if completed == 0:
            failed = self.db.count_runs(experiment_id, status=RunStatus.FAILED.value)
            return ExperimentStatus.FAILED, f"No run completed ({failed} failed); see the runs' error column"
        if not self.db.get_evaluations(experiment_id):
            failed = self.db.count_failed_evaluations(experiment_id)
            return ExperimentStatus.FAILED, (
                f"The judge produced no scores ({failed} failed evaluation(s)); "
                f"see the evaluations' error column")
        return ExperimentStatus.COMPLETED, ""

    def _create_pending_runs(
        self, experiment_id: str, variants: list[Variant], tasks: list[Task]
    ) -> list[Run]:
        """
        Create all Run records in the database as PENDING.
        Skip any that already exist (resume capability).
        """
        existing = self.db.get_runs(experiment_id)
        existing_keys = {
            (r["variant_id"], r["task_id"], r["repeat_index"])
            for r in existing
        }

        new_runs = []
        for variant in variants:
            for task in tasks:
                for repeat in range(self.config.repeats_per_task):
                    key = (variant.id, task.id, repeat)
                    if key in existing_keys:
                        continue  # already exists — skip (resume)

                    rendered = variant.render(task.input)
                    run = make_run(
                        experiment_id=experiment_id,
                        variant_id=variant.id,
                        task_id=task.id,
                        repeat_index=repeat,
                        prompt_rendered=rendered,
                        model=variant.model,
                    )
                    self.db.save_run(run)
                    new_runs.append(run)

        # Also return existing pending runs (from a previous interrupted run)
        pending_existing = [
            self._dict_to_run(r) for r in existing
            if r["status"] == RunStatus.PENDING.value
        ]

        return new_runs + pending_existing

    async def _execute_run(
        self,
        run: Run,
        variant: Variant,
        semaphore: asyncio.Semaphore,
    ) -> Run:
        """
        Execute one run: render prompt → call LLM → save result.
        The semaphore ensures we don't overwhelm the API.
        Raises BudgetExceededError, without calling the API, when the run
        could take spending past the budget; the run then stays PENDING.
        """
        async with semaphore:
            run.model = variant.model
            reservation = self.costs.reserve(
                variant.model,
                len(run.prompt_rendered) + len(variant.system_prompt or ""),
                variant.max_tokens,
            )

            start = time.perf_counter()
            try:
                messages = [{"role": "user", "content": run.prompt_rendered}]
                kwargs = {
                    "model": variant.model,
                    "max_tokens": variant.max_tokens,
                    "temperature": variant.temperature,
                    "messages": messages,
                }
                if variant.system_prompt:
                    kwargs["system"] = variant.system_prompt

                response = await asyncio.wait_for(
                    self.client.messages.create(**kwargs),
                    timeout=self.config.task_timeout_seconds,
                )

                # Tokens first: a reply with no text is still billed.
                run.input_tokens = response.usage.input_tokens
                run.output_tokens = response.usage.output_tokens
                run.response = response_text(response)
                run.status = RunStatus.COMPLETED
                run.latency_ms = (time.perf_counter() - start) * 1000
                run.completed_at = time.time()

                self._completed_runs += 1

                logger.debug(f"[Run] ✓ {run.id} | {variant.name} | "
                             f"{run.input_tokens}in {run.output_tokens}out | "
                             f"{run.latency_ms:.0f}ms")

                if self.on_progress:
                    self.on_progress(run, "completed")

            except asyncio.TimeoutError:
                run.error = f"Timeout after {self.config.task_timeout_seconds}s"
                run.status = RunStatus.FAILED
                self._failed_runs += 1
                logger.warning(f"[Run] TIMEOUT {run.id}")

            except anthropic.RateLimitError:
                # Back off and mark as failed for this attempt
                run.error = "Rate limited"
                run.status = RunStatus.FAILED
                self._failed_runs += 1
                await asyncio.sleep(5)

            except Exception as e:
                run.error = str(e)[:500]
                run.status = RunStatus.FAILED
                run.latency_ms = (time.perf_counter() - start) * 1000
                self._failed_runs += 1
                logger.error(f"[Run] FAILED {run.id}: {e}")

            finally:
                cost = run.cost_usd   # 0 unless the API returned token usage
                self._run_cost += cost
                self.costs.settle(reservation, cost)
                self.db.save_run(run)

            return run

    async def _evaluate_independently(
        self,
        judge: LLMJudge,
        runs: list[Run],
        task_map: dict,
    ):
        """Score each run independently. Used when >2 variants or bias correction off."""
        semaphore = asyncio.Semaphore(self.config.max_concurrent_runs)

        async def evaluate_one(run: Run):
            task = task_map[run.task_id]
            async with semaphore:
                await self._score_single(judge, run, task)

        await self._gather_logging_errors([evaluate_one(r) for r in runs])

    async def _evaluate_with_bias_correction(
        self,
        judge: LLMJudge,
        runs: list[Run],
        task_map: dict,
        variants: list[Variant],
    ):
        """
        Score pairs of variants with position-swap bias correction.
        Only valid when there are exactly 2 variants.
        """
        # Group runs by (task_id, repeat_index)
        run_groups: dict[tuple, dict] = {}
        for run in runs:
            key = (run.task_id, run.repeat_index)
            if key not in run_groups:
                run_groups[key] = {}
            run_groups[key][run.variant_id] = run

        semaphore = asyncio.Semaphore(self.config.max_concurrent_runs)
        var_a = variants[0]
        var_b = variants[1]

        async def evaluate_pair(task_id: str, repeat: int, group: dict):
            run_a = group.get(var_a.id)
            run_b = group.get(var_b.id)
            task = task_map[task_id]

            if not run_a or not run_b:
                # One variant failed — score independently
                for run in group.values():
                    async with semaphore:
                        await self._score_single(judge, run, task)
                return

            async with semaphore:
                try:
                    eval_a, eval_b = await judge.score_pair_with_bias_correction(
                        run_a=run_a,
                        run_b=run_b,
                        task_input=task.input,
                        expected_output=task.expected_output,
                    )
                except Exception as e:
                    if isinstance(e, BudgetExceededError):
                        self._budget_blocked_evals += 2
                    # Both runs lose their score: one round alone would reintroduce position bias.
                    logger.error(f"[BiasEval] judge FAILED task={task_id[:8]} repeat={repeat}: {e}")
                    eval_a = judge.failed_evaluation(run_a, e)
                    eval_b = judge.failed_evaluation(run_b, e)
                else:
                    logger.debug(f"[BiasEval] task={task_id[:8]} repeat={repeat} "
                                 f"A={eval_a.score:.1f} B={eval_b.score:.1f}")
                self.db.save_evaluation(eval_a)
                self.db.save_evaluation(eval_b)

        await self._gather_logging_errors([
            evaluate_pair(task_id, repeat, group)
            for (task_id, repeat), group in run_groups.items()
        ])

    async def _score_single(self, judge: LLMJudge, run: Run, task: Task):
        """Score one run and save it; a judge failure is saved as a FAILED evaluation, never a made-up score."""
        try:
            ev = await judge.score_run(run, task.input, task.expected_output)
        except Exception as e:
            if isinstance(e, BudgetExceededError):
                self._budget_blocked_evals += 1
            logger.error(f"[Eval] judge FAILED run={run.id}: {e}")
            ev = judge.failed_evaluation(run, e)
        else:
            logger.debug(f"[Eval] {run.variant_id[:8]} task={run.task_id[:8]} score={ev.score:.1f}")
        self.db.save_evaluation(ev)

    @staticmethod
    async def _gather_logging_errors(coros):
        """Run coroutines concurrently; log anything that escaped instead of dropping it silently."""
        for result in await asyncio.gather(*coros, return_exceptions=True):
            if isinstance(result, BaseException):
                logger.error(f"[Executor] evaluation step crashed: {result!r}")

    def _dict_to_run(self, d: dict) -> Run:
        """Convert a database row dict back to a Run object."""
        run = Run(
            id=d["id"],
            experiment_id=d["experiment_id"],
            variant_id=d["variant_id"],
            task_id=d["task_id"],
            repeat_index=d["repeat_index"],
            prompt_rendered=d["prompt_rendered"],
            model=d.get("model") or "",
            response=d.get("response", ""),
            status=RunStatus(d["status"]),
            input_tokens=d.get("input_tokens", 0),
            output_tokens=d.get("output_tokens", 0),
            latency_ms=d.get("latency_ms", 0.0),
            error=d.get("error", ""),
            created_at=d.get("created_at", time.time()),
            completed_at=d.get("completed_at", 0.0),
        )
        return run
