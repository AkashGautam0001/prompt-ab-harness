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
  1. Mean + StdDev      → central tendency and spread
  2. Confidence Interval → range where true mean likely falls (95% CI)
  3. Cohen's d          → effect size (is the difference meaningful?)
  4. Win rate           → head-to-head: how often does A beat B per task?
  5. Bootstrap CI       → non-parametric CI (works with small samples)

WHEN TO DECLARE A WINNER:
  DO:    Mean difference > 0.5 points + CI doesn't overlap + n ≥ 10
  DON'T: Mean difference of 0.2 + wide CI + n = 5
"""

import math
import random
import logging
from typing import Optional
from core.models import (
    Variant, VariantResult, ExperimentConfig, WinReason
)
from storage.database import Database
from core import pricing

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

    if pooled_std == 0:
        return 0.0
    return abs(mean(group_a) - mean(group_b)) / pooled_std


def compute_win_rate(
    scores_by_task: dict,   # {task_id: {variant_id: [scores]}}
    variant_id: str,
    all_variant_ids: list[str],
) -> float:
    """
    Win rate: fraction of tasks where this variant has the highest mean score.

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
        my_mean = mean(variant_scores.get(variant_id, [0]))
        others_means = [
            mean(variant_scores.get(vid, [0]))
            for vid in all_variant_ids if vid != variant_id
        ]
        if not others_means:
            continue
        total += 1
        if my_mean >= max(others_means):
            wins += 1

    return wins / total if total > 0 else 0.0


def ci_overlap(ci_a: tuple, ci_b: tuple) -> bool:
    """True if two confidence intervals overlap."""
    return not (ci_a[1] < ci_b[0] or ci_b[1] < ci_a[0])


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

            ci = bootstrap_ci(scores)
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
                mean_score=mean(scores),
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
            ))

        return sorted(results, key=lambda r: r.mean_score, reverse=True)

    def determine_winner(
        self,
        results: list[VariantResult],
        min_samples: int = 3,
    ) -> tuple[Optional[VariantResult], WinReason, dict]:
        """
        Declare a winner based on statistical evidence.

        DECISION LOGIC:
          1. Need at least min_samples to make any claim
          2. If CIs overlap → statistical tie (inconclusive)
          3. If CIs don't overlap → winner by higher mean
          4. Also check effect size — ignore negligible differences

        Returns: (winner, reason, analysis_details)
        """
        if len(results) < 2:
            return results[0] if results else None, WinReason.HIGHER_SCORE, {}

        best = results[0]
        second = results[1]

        analysis = {
            "mean_difference": round(best.mean_score - second.mean_score, 3),
            "winner_ci": best.confidence_interval,
            "runner_up_ci": second.confidence_interval,
            "ci_overlap": ci_overlap(best.confidence_interval, second.confidence_interval),
            "winner_reliable": best.is_reliable,
            "samples": best.run_count,
        }

        # Not enough data
        if best.run_count < min_samples:
            analysis["conclusion"] = "Insufficient data — run more tasks"
            return best, WinReason.STATISTICAL_TIE, analysis

        # Check effect size
        d = cohens_d(best.scores, second.scores)
        analysis["cohens_d"] = round(d, 3)
        analysis["effect_size"] = effect_size_label(d)

        if d < 0.2:
            analysis["conclusion"] = "Effect size negligible — variants are equivalent"
            return best, WinReason.STATISTICAL_TIE, analysis

        # Check CI overlap
        if ci_overlap(best.confidence_interval, second.confidence_interval):
            analysis["conclusion"] = (
                f"Confidence intervals overlap — results are inconclusive. "
                f"Run more tasks to resolve."
            )
            return best, WinReason.STATISTICAL_TIE, analysis

        analysis["conclusion"] = (
            f"'{best.variant_name}' wins with mean {best.mean_score:.2f} vs "
            f"{second.mean_score:.2f} (Cohen's d={d:.2f}, {effect_size_label(d)} effect)"
        )

        # Determine primary win reason
        if best.mean_score > second.mean_score:
            reason = WinReason.HIGHER_SCORE
        elif best.win_rate > second.win_rate:
            reason = WinReason.MORE_WINS
        else:
            reason = WinReason.HIGHER_SCORE

        return best, reason, analysis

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
                "cohens_d": analysis_details.get("cohens_d"),
                "mean_difference": analysis_details.get("mean_difference"),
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
