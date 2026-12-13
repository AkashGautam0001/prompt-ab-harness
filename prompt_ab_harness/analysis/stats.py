"""
analysis/stats.py — Statistical Analysis Engine
═════════════════════════════════════════════════

WHY STATISTICS MATTER IN A/B TESTING:
  "Variant A scored 7.2, Variant B scored 6.9. A is better."
  Is it? With 5 samples each and high variance, probably not.
  With 50 samples each and low variance, almost certainly yes.

  Statistics is the difference between:
  - "Variant A looks better in this sample"
  - "Variant A is better with 95% confidence"

  The second statement requires math. This module does that math.

KEY CONCEPTS USED:
  1. The TASK is the unit  → repeats of one task share its difficulty, so they
                             are averaged first; counting them as independent
                             samples makes confidence intervals far too narrow.
  2. Paired comparison     → every variant answers the same tasks, so compare
                             them task by task (difference per task), which
                             removes task difficulty from the noise.
  3. Bootstrap CI          → non-parametric CI over tasks (no normality assumed)
  4. Paired effect size    → mean difference / SD of differences (d_z):
                             is the difference meaningful, not just detectable?
  5. Win rate              → share of tasks a variant wins (ties split)

WHEN TO DECLARE A WINNER (top two variants):
  ≥ min_samples tasks scored for both + 95% CI of the per-task difference
  excludes 0 + effect size at least "small" (d_z ≥ 0.2). Otherwise: tie.
  With 3+ variants only the top two are tested, so treat the result as a
  lead, not a ranking of all variants.
"""

import math
import random
import logging
from typing import Optional
from prompt_ab_harness.core.models import (
    Variant, VariantResult, ExperimentConfig, WinReason
)
from prompt_ab_harness.storage.database import Database
from prompt_ab_harness.core import pricing

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# MATH HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    variance = sum((x - m) ** 2 for x in values) / (len(values) - 1)
    return math.sqrt(variance)


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    if n % 2 == 0:
        return (s[n // 2 - 1] + s[n // 2]) / 2
    return s[n // 2]


def bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """
    Bootstrap confidence interval — no normality assumption needed.

    WHY BOOTSTRAP over t-distribution:
      t-distribution assumes normal data. LLM scores are bounded [0,10]
      and often skewed. Bootstrap makes no distributional assumptions.
      It's more honest for small, non-normal samples.

    HOW IT WORKS:
      1. Resample with replacement 1000 times
      2. Compute mean of each resample
      3. The 2.5th to 97.5th percentile of resample means = 95% CI
    """
    if len(values) < 2:
        m = mean(values)
        return (m, m)

    rng = random.Random(seed)
    bootstrap_means = []
    for _ in range(n_bootstrap):
        resample = [rng.choice(values) for _ in range(len(values))]
        bootstrap_means.append(mean(resample))

    bootstrap_means.sort()
    alpha = 1 - confidence
    lo_idx = int(n_bootstrap * alpha / 2)
    hi_idx = int(n_bootstrap * (1 - alpha / 2))
    return (bootstrap_means[lo_idx], bootstrap_means[hi_idx])


def cohens_d(group_a: list[float], group_b: list[float]) -> float:
    """
    Cohen's d effect size: how many standard deviations apart are the means?

    Interpretation:
      |d| < 0.2  → negligible (don't bother switching)
      0.2–0.5    → small (might be worth switching)
      0.5–0.8    → medium (likely worth switching)
      > 0.8      → large (definitely switch)

    WHY THIS MATTERS:
      Statistical significance ≠ practical significance.
      With enough samples, even a 0.01 point difference can be "significant".
      Cohen's d tells you if the difference is actually meaningful.
    """
    if not group_a or not group_b:
        return 0.0

    pooled_std = math.sqrt(
        ((len(group_a) - 1) * std(group_a) ** 2 + (len(group_b) - 1) * std(group_b) ** 2)
        / (len(group_a) + len(group_b) - 2)
    ) if (len(group_a) + len(group_b) - 2) > 0 else 1.0

    diff = abs(mean(group_a) - mean(group_b))
    if pooled_std == 0:
        # No spread at all: any difference is as large as an effect can be.
        return 0.0 if diff == 0 else math.inf
    return diff / pooled_std


def compute_win_rate(
    scores_by_task: dict,   # {task_id: {variant_id: [scores]}}
    variant_id: str,
    all_variant_ids: list[str],
) -> float:
    """
    Win rate: fraction of tasks where this variant has the highest mean score.
    A tie is split: k variants tied for the top each get 1/k of that task.
    Only variants scored on a task take part in it (a missing score is not a 0).

    WHY WIN RATE alongside mean score:
      Mean score measures absolute quality.
      Win rate measures relative quality.
      A variant might have a lower mean but win more tasks
      (consistent above-median vs. a few very high scores).
      Both metrics together give a fuller picture.
    """
    wins = 0
    total = 0
    for task_id, variant_scores in scores_by_task.items():
        if variant_id not in variant_scores:
            continue
        my_mean = mean(variant_scores[variant_id])
        others_means = [
            mean(variant_scores[vid])
            for vid in all_variant_ids if vid != variant_id and variant_scores.get(vid)
        ]
        if not others_means:
            continue
        total += 1
        top = max(others_means)
        if my_mean > top:
            wins += 1
        elif my_mean == top:
            wins += 1 / (1 + others_means.count(top))

    return wins / total if total > 0 else 0.0


def ci_overlap(ci_a: tuple, ci_b: tuple) -> bool:
    """True if two confidence intervals overlap."""
    return not (ci_a[1] < ci_b[0] or ci_b[1] < ci_a[0])


def task_means(scores_by_task: dict, variant_id: str) -> dict:
    """{task_id: mean score of this variant's repeats on that task}."""
    return {tid: mean(by_var[variant_id])
            for tid, by_var in scores_by_task.items() if by_var.get(variant_id)}


def paired_differences(a: dict, b: dict) -> list[float]:
    """Per-task differences a - b, over the tasks both were scored on."""
    return [a[t] - b[t] for t in sorted(a.keys() & b.keys())]


def paired_effect_size(diffs: list[float]) -> float:
    """d_z = mean difference / SD of the differences. inf when every task differs by the same amount."""
    if not diffs:
        return 0.0
    m, s = mean(diffs), std(diffs)
    if s == 0:
        return 0.0 if m == 0 else math.inf
    return abs(m) / s


def effect_size_label(d: float) -> str:
    """Human-readable Cohen's d label."""
    d = abs(d)
    if d < 0.2:   return "negligible"
    if d < 0.5:   return "small"
    if d < 0.8:   return "medium"
    return "large"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ANALYSER
# ─────────────────────────────────────────────────────────────────────────────

class ExperimentAnalyser:
    """
    Computes aggregate statistics from raw evaluation scores.

    USAGE:
      analyser = ExperimentAnalyser(db)
      results = analyser.compute_results(experiment_id, variants)
      winner, reason = analyser.determine_winner(results)
      report = analyser.build_report(experiment_id, variants, results, winner)
    """

    def __init__(self, db: Database):
        self.db = db

    def compute_results(
        self,
        experiment_id: str,
        variants: list[Variant],
    ) -> list[VariantResult]:
        """
        Compute VariantResult for each variant.
        This is the main analysis function.
        """
        scores_by_variant = self.db.get_scores_by_variant(experiment_id)
        scores_by_task = self.db.get_scores_by_task_and_variant(experiment_id)
        category_scores = self.db.get_category_scores(experiment_id)
        cost_summary = self.db.get_experiment_cost_summary(experiment_id)
        all_runs = self.db.get_runs(experiment_id)
        evals = self.db.get_evaluations(experiment_id)
        all_variant_ids = [v.id for v in variants]

        # Aggregate criteria scores per variant
        criteria_by_variant: dict[str, dict[str, list]] = {}
        for ev in evals:
            vid = ev["variant_id"]
            if vid not in criteria_by_variant:
                criteria_by_variant[vid] = {}
            for crit, score in ev.get("criteria_scores", {}).items():
                if crit not in criteria_by_variant[vid]:
                    criteria_by_variant[vid][crit] = []
                criteria_by_variant[vid][crit].append(float(score))

        # Aggregate latency and cost per variant
        latency_by_variant: dict[str, list] = {}
        tokens_by_variant: dict[str, int] = {}
        cost_by_variant: dict[str, float] = {}
        failed_by_variant: dict[str, int] = {}
        variant_models = {v.id: v.model for v in variants}
        for run in all_runs:
            vid = run["variant_id"]
            # Every billed run costs money, including one that failed after the API answered.
            if run["input_tokens"] or run["output_tokens"]:
                model = run.get("model") or variant_models.get(vid, "")
                cost_by_variant[vid] = cost_by_variant.get(vid, 0.0) + pricing.cost_usd(
                    model, run["input_tokens"], run["output_tokens"])
            if run["status"] == "completed":
                latency_by_variant.setdefault(vid, []).append(run["latency_ms"])
                tokens_by_variant[vid] = tokens_by_variant.get(vid, 0) + \
                    run["input_tokens"] + run["output_tokens"]
            elif run["status"] == "failed":
                failed_by_variant[vid] = failed_by_variant.get(vid, 0) + 1

        results = []
        for variant in variants:
            vid = variant.id
            scores = scores_by_variant.get(vid, [])

            if not scores:
                # No evaluations yet
                results.append(VariantResult(
                    variant_id=vid, variant_name=variant.name,
                    run_count=0, scores=[], mean_score=0, std_score=0,
                    median_score=0, min_score=0, max_score=0,
                    confidence_interval=(0, 0), win_rate=0,
                    total_cost_usd=cost_by_variant.get(vid, 0.0), total_tokens=0, avg_latency_ms=0,
                    failure_count=failed_by_variant.get(vid, 0),
                    category_scores={}, criteria_means={},
                ))
                continue

            per_task = task_means(scores_by_task, vid)
            ci = bootstrap_ci(list(per_task.values()))     # resample tasks, not runs
            wr = compute_win_rate(scores_by_task, vid, all_variant_ids)
            crit_means = {
                k: mean(v) for k, v in criteria_by_variant.get(vid, {}).items()
            }
            lats = latency_by_variant.get(vid, [])

            results.append(VariantResult(
                variant_id=vid,
                variant_name=variant.name,
                run_count=len(scores),
                scores=scores,
                mean_score=mean(list(per_task.values())),   # every task weighs the same
                std_score=std(scores),
                median_score=median(scores),
                min_score=min(scores),
                max_score=max(scores),
                confidence_interval=ci,
                win_rate=wr,
                total_cost_usd=cost_by_variant.get(vid, 0.0),
                total_tokens=tokens_by_variant.get(vid, 0),
                avg_latency_ms=mean(lats) if lats else 0.0,
                failure_count=failed_by_variant.get(vid, 0),
                category_scores=category_scores.get(vid, {}),
                criteria_means=crit_means,
                task_means=per_task,
            ))

        return sorted(results, key=lambda r: r.mean_score, reverse=True)

    def determine_winner(
        self,
        results: list[VariantResult],
        min_samples: int = 5,
    ) -> tuple[Optional[VariantResult], WinReason, dict]:
        """
        Declare a winner between the top two variants, from paired per-task evidence.

        DECISION LOGIC:
          1. Need at least min_samples TASKS scored for both variants
          2. Paired effect size d_z below 0.2 → equivalent (tie)
          3. 95% bootstrap CI of the mean per-task difference includes 0 → inconclusive (tie)
          4. Otherwise the variant ahead on the paired difference wins

        Returns: (leader, reason, analysis_details). The leader is returned even
        for a tie; check reason (STATISTICAL_TIE) before calling it a winner.
        """
        if len(results) < 2:
            return results[0] if results else None, WinReason.HIGHER_SCORE, {}

        best, second = results[0], results[1]
        diffs = paired_differences(best.task_means, second.task_means)
        if diffs and mean(diffs) < 0:
            # Ranked by overall mean, but behind on the tasks both answered: the pair decides.
            best, second = second, best
            diffs = [-x for x in diffs]

        analysis = {
            "paired_tasks": len(diffs),
            "mean_difference": round(mean(diffs), 3) if diffs else round(best.mean_score - second.mean_score, 3),
            "winner_ci": best.confidence_interval,
            "runner_up_ci": second.confidence_interval,
            "ci_overlap": ci_overlap(best.confidence_interval, second.confidence_interval),
            "winner_reliable": best.is_reliable,
            "samples": best.run_count,
        }

        if len(diffs) < min_samples:
            analysis["conclusion"] = (
                f"Insufficient data — {len(diffs)} task(s) scored for both variants; "
                f"need at least {min_samples}. Add tasks (repeats of the same tasks don't count)."
            )
            return best, WinReason.STATISTICAL_TIE, analysis

        d = paired_effect_size(diffs)
        diff_ci = bootstrap_ci(diffs)
        analysis["effect_size_d"] = None if math.isinf(d) else round(d, 3)
        analysis["effect_size"] = effect_size_label(d)
        analysis["difference_ci"] = (round(diff_ci[0], 3), round(diff_ci[1], 3))

        if d < 0.2:
            analysis["conclusion"] = "Effect size negligible — variants are equivalent"
            return best, WinReason.STATISTICAL_TIE, analysis

        if diff_ci[0] <= 0:
            analysis["conclusion"] = (
                f"95% CI of the per-task difference [{diff_ci[0]:.2f}, {diff_ci[1]:.2f}] "
                f"includes 0 — inconclusive. Add more tasks to resolve."
            )
            return best, WinReason.STATISTICAL_TIE, analysis

        d_text = "every task differs by the same amount" if math.isinf(d) else f"d_z={d:.2f}"
        analysis["conclusion"] = (
            f"'{best.variant_name}' wins by {mean(diffs):.2f} points per task "
            f"(95% CI [{diff_ci[0]:.2f}, {diff_ci[1]:.2f}], {len(diffs)} tasks, "
            f"{d_text}, {effect_size_label(d)} effect)"
        )
        return best, WinReason.HIGHER_SCORE, analysis

    def build_report(
        self,
        experiment_id: str,
        variants: list[Variant],
        results: list[VariantResult],
        winner: Optional[VariantResult],
        winner_reason: WinReason,
        analysis_details: dict,
        config: ExperimentConfig,
    ) -> dict:
        """
        Build the complete report dict — used by both CLI display and JSON export.
        """
        exp = self.db.get_experiment(experiment_id)
        cost_summary = self.db.get_experiment_cost_summary(experiment_id)
        run_cost = sum(r.total_cost_usd for r in results)
        judge_cost = (exp.get("judge_cost_usd") or 0.0) if exp else 0.0

        return {
            "experiment": {
                "id": experiment_id,
                "name": exp["name"] if exp else "",
                "description": exp["description"] if exp else "",
                "status": exp["status"] if exp else "",
                "status_reason": (exp.get("error") or "") if exp else "",
            },
            "config": config.to_dict(),
            "winner": {
                "variant_id": winner.variant_id if winner else None,
                "variant_name": winner.variant_name if winner else None,
                "reason": winner_reason.value if winner else None,
                "conclusion": analysis_details.get("conclusion", ""),
                "effect_size": analysis_details.get("effect_size", ""),
                "effect_size_d": analysis_details.get("effect_size_d"),
                "mean_difference": analysis_details.get("mean_difference"),
                "difference_ci": analysis_details.get("difference_ci"),
                "paired_tasks": analysis_details.get("paired_tasks"),
                "ci_overlap": analysis_details.get("ci_overlap"),
            },
            "variants": [r.to_dict() for r in results],
            "cost_summary": {
                "total_runs": cost_summary.get("run_count", 0),
                "total_tokens": (cost_summary.get("total_input", 0) or 0) +
                                (cost_summary.get("total_output", 0) or 0),
                "avg_latency_ms": round(cost_summary.get("avg_latency", 0) or 0, 1),
                "failed_runs": cost_summary.get("failed_count", 0) or 0,
                "pending_runs": cost_summary.get("pending_count", 0) or 0,
                "run_cost_usd": round(run_cost, 6),
                "judge_cost_usd": round(judge_cost, 6),
                "total_cost_usd": round(run_cost + judge_cost, 6),
                # Judge failures: these runs have no score and are left out of every statistic.
                "failed_evaluations": self.db.count_failed_evaluations(experiment_id),
            },
        }
