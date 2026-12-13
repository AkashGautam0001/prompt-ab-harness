"""
examples/usage.py — Complete Usage Examples
════════════════════════════════════════════

Run any example:
  python examples/usage.py basic
  python examples/usage.py advanced
  python examples/usage.py async_example
  python examples/usage.py analyse_only
  python examples/usage.py noapi       ← No API key needed
"""

import sys
import asyncio


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 1: Basic A/B Test — simplest possible usage
# ─────────────────────────────────────────────────────────────────────────────
def example_basic():
    """
    The minimal working example.
    Two prompt variants, five tasks, default settings.

    WHAT YOU LEARN:
    - The full API is just: create → add_variant × N → add_tasks → run → report
    - Method chaining makes setup readable
    - Results give you: winner, scores, CIs, and a cost summary
    """
    from prompt_ab_harness import ABTestHarness

    harness = ABTestHarness.create(
        name="Basic Style Test",
        description="Is step-by-step better than direct answers?",
        repeats=2,           # run each variant×task 2 times
        budget_usd=1.0,      # hard stop at $1
    )

    # Variant A: direct
    harness.add_variant(
        name="direct",
        template="Answer directly and concisely:\n\n{{task}}",
    )

    # Variant B: chain-of-thought
    harness.add_variant(
        name="chain_of_thought",
        template="Think step by step, then give your final answer:\n\n{{task}}",
    )

    # Test tasks
    harness.add_tasks([
        "What is the difference between == and is in Python?",
        "Explain what a decorator is.",
        "What is the GIL in Python and why does it exist?",
        "When should you use a generator instead of a list?",
        "What does async/await do and when should you use it?",
    ], category="python")

    print(f"\n🚀 Running: {harness.config.name}")
    results = harness.run(show_progress=True)

    results.print_report()
    results.export_json("basic_results.json")

    print(f"\nWinner: {results.get_winner_name()}")
    print(f"Conclusive: {results.is_conclusive()}")
    print(f"Head-to-head table:")
    for row in results.head_to_head_table():
        print(f"  {row}")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 2: Advanced — custom criteria, categories, expected outputs
# ─────────────────────────────────────────────────────────────────────────────
def example_advanced():
    """
    Advanced usage: custom scoring criteria, task categories,
    expected outputs for accuracy scoring, and CSV export.

    WHAT YOU LEARN:
    - Custom criteria shape what "quality" means for your use case
    - Categories let you see where each variant wins/loses
    - expected_output enables the judge to check factual accuracy
    - Export to CSV for Excel / data analysis
    """
    from prompt_ab_harness import ABTestHarness

    harness = ABTestHarness.create(
        name="Customer Support Tone",
        repeats=3,
        criteria=["helpfulness", "empathy", "clarity", "professionalism"],
        correct_bias=True,
    )

    harness.add_variant(
        name="formal",
        template="Customer: {{task}}\n\nYou are a professional support agent. Respond formally.",
        system_prompt="You are a formal, solution-focused customer support agent.",
    )

    harness.add_variant(
        name="empathetic",
        template="Customer: {{task}}\n\nRespond with empathy before providing the solution.",
        system_prompt="You are a warm, empathetic customer support agent who acknowledges feelings first.",
    )

    # Tasks with categories and expected outputs
    harness.add_task(
        "My order hasn't arrived and it's been 3 weeks!",
        category="shipping",
    )
    harness.add_task(
        "I was charged twice for the same item.",
        category="billing",
    )
    harness.add_task(
        "The product I received doesn't match the description.",
        category="returns",
    )
    harness.add_task(
        "I can't reset my password — the email never arrives.",
        category="account",
    )
    harness.add_task(
        "Your API keeps returning 500 errors and I have a production deployment.",
        category="technical",
    )

    results = harness.run()
    results.print_report()
    results.export_csv("support_tone_results.csv")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 3: Async — for use in async web applications
# ─────────────────────────────────────────────────────────────────────────────
async def example_async():
    """
    Using the harness in an async context (FastAPI, Jupyter, etc.)

    WHAT YOU LEARN:
    - Use arun() instead of run() in async contexts
    - Can await multiple experiments concurrently
    - Status check while running
    """
    from prompt_ab_harness import ABTestHarness
    import asyncio

    harness_1 = ABTestHarness.create(name="Async Test 1", repeats=2)
    harness_1.add_variant("v1", "Brief: {{task}}")
    harness_1.add_variant("v2", "Detailed: {{task}}")
    harness_1.add_tasks(["What is Python?", "What is async?"])

    harness_2 = ABTestHarness.create(name="Async Test 2", repeats=2)
    harness_2.add_variant("v1", "{{task}}")
    harness_2.add_variant("v2", "Answer in one sentence: {{task}}")
    harness_2.add_tasks(["What is a class?", "What is inheritance?"])

    # Run both experiments concurrently!
    results_1, results_2 = await asyncio.gather(
        harness_1.arun(show_progress=False),
        harness_2.arun(show_progress=False),
    )

    print(f"Experiment 1 winner: {results_1.get_winner_name()}")
    print(f"Experiment 2 winner: {results_2.get_winner_name()}")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 4: Analyse Only — re-analyse without new API calls
# ─────────────────────────────────────────────────────────────────────────────
def example_analyse_only():
    """
    Re-analyse a completed experiment from the database.
    No new API calls — just re-compute the statistics.

    USE CASE: You ran an experiment, want to try different statistical
    thresholds, or look at the data differently.
    """
    from prompt_ab_harness import ABTestHarness
    from prompt_ab_harness.storage.database import Database
    from prompt_ab_harness.analysis.stats import ExperimentAnalyser
    from prompt_ab_harness.core.models import ExperimentConfig, WinReason
    from prompt_ab_harness.core.harness import ExperimentResults

    db = Database("prompt_ab.db")
    experiments = db.list_experiments(limit=1)
    if not experiments:
        print("No experiments found. Run an experiment first.")
        return

    exp = experiments[0]
    exp_id = exp["id"]
    print(f"Re-analysing: {exp['name']} ({exp_id})")

    import json
    config_data = json.loads(exp["config_json"])
    config = ExperimentConfig(**{k: v for k, v in config_data.items()
                                  if k in ExperimentConfig.__dataclass_fields__})
    variants = db.get_variants(exp_id)
    analyser = ExperimentAnalyser(db)
    results_list = analyser.compute_results(exp_id, variants)
    winner, reason, analysis = analyser.determine_winner(results_list, min_samples=2)
    report = analyser.build_report(exp_id, variants, results_list, winner, reason, analysis, config)

    results = ExperimentResults(
        experiment_id=exp_id,
        experiment_name=exp["name"],
        variant_results=results_list,
        winner=winner, winner_reason=reason,
        analysis=analysis, raw_report=report,
    )
    results.print_report()


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE 5: No API — demonstrates everything without calling the API
# ─────────────────────────────────────────────────────────────────────────────
def example_noapi():
    """
    Shows all statistical and data model features without any API calls.
    Perfect for understanding the system before spending money.

    WHAT YOU LEARN:
    - How scores are aggregated into statistics
    - How the winner is determined
    - What confidence intervals mean
    - How bias correction works
    """
    from prompt_ab_harness.analysis.stats import (
        mean, std, median, bootstrap_ci, cohens_d,
        compute_win_rate, effect_size_label, ci_overlap
    )
    from prompt_ab_harness.core.models import WinReason, VariantResult

    print("\n" + "="*60)
    print("STATISTICS DEMONSTRATION — No API needed")
    print("="*60)

    # Simulate variant scores
    variant_a_scores = [8.5, 8.0, 9.0, 7.5, 8.5, 8.0, 9.5, 8.0, 7.5, 8.5]
    variant_b_scores = [6.5, 7.0, 6.0, 7.5, 6.5, 7.0, 6.0, 6.5, 7.0, 6.5]

    print(f"\nVariant A scores: {variant_a_scores}")
    print(f"Variant B scores: {variant_b_scores}")

    # Basic stats
    print(f"\nVariant A:")
    print(f"  Mean:   {mean(variant_a_scores):.2f}")
    print(f"  StdDev: {std(variant_a_scores):.2f}")
    print(f"  Median: {median(variant_a_scores):.2f}")

    ci_a = bootstrap_ci(variant_a_scores)
    ci_b = bootstrap_ci(variant_b_scores)
    print(f"  95% CI: [{ci_a[0]:.2f}, {ci_a[1]:.2f}]")

    print(f"\nVariant B:")
    print(f"  Mean:   {mean(variant_b_scores):.2f}")
    print(f"  StdDev: {std(variant_b_scores):.2f}")
    print(f"  95% CI: [{ci_b[0]:.2f}, {ci_b[1]:.2f}]")

    # Effect size
    d = cohens_d(variant_a_scores, variant_b_scores)
    print(f"\nEffect size (Cohen's d): {d:.2f} → {effect_size_label(d)}")

    # CI overlap
    overlap = ci_overlap(ci_a, ci_b)
    print(f"CI overlap: {overlap}")

    if not overlap and d > 0.5:
        print("\n✅ VERDICT: Variant A wins clearly.")
        print("   Non-overlapping CIs + medium+ effect size = reliable result.")
    elif overlap:
        print("\n⚠️  VERDICT: Inconclusive — confidence intervals overlap.")
        print("   Run more tasks to get a clearer signal.")

    # Win rate simulation
    scores_by_task = {
        f"task_{i}": {
            "var_a": [variant_a_scores[i]],
            "var_b": [variant_b_scores[i]],
        }
        for i in range(len(variant_a_scores))
    }
    wr_a = compute_win_rate(scores_by_task, "var_a", ["var_a", "var_b"])
    wr_b = compute_win_rate(scores_by_task, "var_b", ["var_a", "var_b"])
    print(f"\nWin rate A: {wr_a:.0%}")
    print(f"Win rate B: {wr_b:.0%}")

    # Bias correction demonstration
    print("\n" + "-"*40)
    print("POSITION BIAS CORRECTION DEMO")
    print("-"*40)
    print("Round 1 (A first): A=8.5, B=6.0  ← judge may favour A for being first")
    print("Round 2 (B first): A=7.5, B=7.0  ← now judge slightly favours B")
    print("Corrected A = (8.5 + 7.5) / 2 = 8.0")
    print("Corrected B = (6.0 + 7.0) / 2 = 6.5")
    print("Position bias cancelled. Result is reliable.")


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────
EXAMPLES = {
    "basic":        example_basic,
    "advanced":     example_advanced,
    "async_example": lambda: asyncio.run(example_async()),
    "analyse_only": example_analyse_only,
    "noapi":        example_noapi,
}

if __name__ == "__main__":
    # A Windows console on a legacy code page cannot encode emoji: print '?' instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(errors="replace")
    mode = sys.argv[1] if len(sys.argv) > 1 else "noapi"
    if mode not in EXAMPLES:
        print(f"Unknown example: {mode}")
        print(f"Available: {', '.join(EXAMPLES.keys())}")
        sys.exit(1)
    EXAMPLES[mode]()
