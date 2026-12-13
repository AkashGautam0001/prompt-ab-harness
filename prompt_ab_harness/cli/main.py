"""
prompt_ab_harness/cli/main.py — Command-Line Interface (`prompt-ab`)
══════════════════════════════════════
Commands:
  prompt-ab run      --config experiment.json
  prompt-ab list
  prompt-ab show     --id exp_abc12345
  prompt-ab export   --id exp_abc12345 --format json
  prompt-ab delete   --id exp_abc12345
  prompt-ab resume   --id exp_abc12345 [--retry-failed] [--budget 5.0]
  prompt-ab quick
"""

import argparse
import json
import sys
import logging


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s"
)
for noisy in ("httpx", "anthropic", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_run(args):
    """Run an experiment from a config JSON file."""
    from prompt_ab_harness.core.harness import ABTestHarness

    with open(args.config) as f:
        cfg = json.load(f)

    harness = ABTestHarness.create(
        name=cfg["name"],
        description=cfg.get("description", ""),
        repeats=cfg.get("repeats", 3),
        judge_model=cfg.get("judge_model", "claude-haiku-4-5-20251001"),
        correct_bias=cfg.get("correct_bias", True),
        max_concurrent=cfg.get("max_concurrent", 5),
        criteria=cfg.get("criteria"),
        budget_usd=cfg.get("budget_usd"),
        db_path=args.db,
    )

    for v in cfg["variants"]:
        harness.add_variant(
            name=v["name"],
            template=v["template"],
            system_prompt=v.get("system_prompt"),
            model=v.get("model", "claude-haiku-4-5-20251001"),
            temperature=v.get("temperature"),   # ignored with a warning if present
        )

    tasks = cfg.get("tasks", [])
    for t in tasks:
        if isinstance(t, str):
            harness.add_task(t)
        elif isinstance(t, dict):
            harness.add_task(t["input"], expected_output=t.get("expected_output"),
                             category=t.get("category", "general"))

    if cfg.get("task_file"):
        harness.add_tasks_from_file(cfg["task_file"])

    print(f"\n🚀 Starting experiment: {cfg['name']}")
    print(f"   Variants: {len(harness._variants)}")
    print(f"   Tasks:    {len(harness._tasks)}")
    print(f"   Repeats:  {harness.config.repeats_per_task}")
    print()

    results = harness.run(show_progress=True)
    results.print_report()

    if args.output:
        results.export_json(args.output)


def cmd_resume(args):
    """Continue a paused, interrupted or partly failed experiment."""
    from prompt_ab_harness.core.harness import ABTestHarness

    kwargs = {} if args.budget is None else {"budget_usd": args.budget}
    try:
        harness = ABTestHarness.load(args.id, db_path=args.db, **kwargs)
    except ValueError as e:
        print(e)
        sys.exit(1)

    print(f"\n▶ Resuming experiment: {harness.config.name} ({args.id})")
    results = harness.resume(retry_failed=args.retry_failed, show_progress=True)
    results.print_report()

    if args.output:
        results.export_json(args.output)


def cmd_list(args):
    """List all experiments in the database."""
    from prompt_ab_harness.storage.database import Database
    from prompt_ab_harness.cli.display import print_experiment_list

    db = Database(args.db)
    experiments = db.list_experiments(limit=50)
    print_experiment_list(experiments)


def cmd_show(args):
    """Show results for a specific experiment."""
    from prompt_ab_harness.storage.database import Database
    from prompt_ab_harness.analysis.stats import ExperimentAnalyser
    from prompt_ab_harness.core.models import ExperimentConfig
    from prompt_ab_harness.core.harness import ExperimentResults
    from prompt_ab_harness.core.models import WinReason
    import json

    db = Database(args.db)
    exp = db.get_experiment(args.id)
    if not exp:
        print(f"Experiment not found: {args.id}")
        sys.exit(1)

    config_data = json.loads(exp["config_json"])
    config = ExperimentConfig(**{k: v for k, v in config_data.items()
                                  if k in ExperimentConfig.__dataclass_fields__})

    variants = db.get_variants(args.id)
    analyser = ExperimentAnalyser(db)
    variant_results = analyser.compute_results(args.id, variants)
    winner, reason, analysis = analyser.determine_winner(variant_results)
    report = analyser.build_report(args.id, variants, variant_results, winner, reason, analysis, config)

    results = ExperimentResults(
        experiment_id=args.id,
        experiment_name=exp["name"],
        variant_results=variant_results,
        winner=winner,
        winner_reason=reason,
        analysis=analysis,
        raw_report=report,
    )
    results.print_report()


def cmd_export(args):
    """Export experiment results to JSON or CSV."""
    from prompt_ab_harness.storage.database import Database
    from prompt_ab_harness.analysis.stats import ExperimentAnalyser
    from prompt_ab_harness.core.models import ExperimentConfig, WinReason
    from prompt_ab_harness.core.harness import ExperimentResults
    import json

    db = Database(args.db)
    exp = db.get_experiment(args.id)
    if not exp:
        print(f"Experiment not found: {args.id}")
        sys.exit(1)

    config_data = json.loads(exp["config_json"])
    config = ExperimentConfig(**{k: v for k, v in config_data.items()
                                  if k in ExperimentConfig.__dataclass_fields__})
    variants = db.get_variants(args.id)
    analyser = ExperimentAnalyser(db)
    variant_results = analyser.compute_results(args.id, variants)
    winner, reason, analysis = analyser.determine_winner(variant_results)
    report = analyser.build_report(args.id, variants, variant_results, winner, reason, analysis, config)

    results = ExperimentResults(
        experiment_id=args.id,
        experiment_name=exp["name"],
        variant_results=variant_results,
        winner=winner, winner_reason=reason,
        analysis=analysis, raw_report=report,
    )

    fmt = args.format.lower()
    out = args.output or f"{args.id}.{fmt}"
    if fmt == "json":
        results.export_json(out)
    elif fmt == "csv":
        results.export_csv(out)
    else:
        print(f"Unknown format: {fmt}. Use json or csv.")


def cmd_delete(args):
    """Delete an experiment and all its data."""
    from prompt_ab_harness.storage.database import Database

    db = Database(args.db)
    exp = db.get_experiment(args.id)
    if not exp:
        print(f"Experiment not found: {args.id}")
        sys.exit(1)

    confirm = input(f"Delete '{exp['name']}' ({args.id})? [y/N] ")
    if confirm.lower() == "y":
        db.delete_experiment(args.id)
        print(f"Deleted: {args.id}")
    else:
        print("Cancelled.")


def cmd_quick(args):
    """Quick experiment from command line — no config file needed."""
    from prompt_ab_harness.core.harness import ABTestHarness
    import sys

    print("Quick A/B Test Setup")
    print("═" * 40)

    name = input("Experiment name: ").strip() or "Quick Test"
    print("\nEnter prompt variants (template must contain {{task}}):")

    variants = []
    i = 1
    while True:
        vname = input(f"  Variant {i} name (or Enter to finish): ").strip()
        if not vname:
            break
        tmpl = input(f"  Variant {i} template: ").strip()
        if "{{task}}" not in tmpl:
            print("  ⚠ Template must contain {{task}} — adding it at the end")
            tmpl += " {{task}}"
        variants.append((vname, tmpl))
        i += 1

    if len(variants) < 2:
        print("Need at least 2 variants.")
        sys.exit(1)

    print("\nEnter test tasks (one per line, empty line to finish):")
    tasks = []
    while True:
        t = input("  Task: ").strip()
        if not t:
            break
        tasks.append(t)

    if not tasks:
        print("Need at least 1 task.")
        sys.exit(1)

    harness = ABTestHarness.create(name=name, db_path=args.db)
    for vname, tmpl in variants:
        harness.add_variant(vname, tmpl)
    harness.add_tasks(tasks)

    print(f"\n🚀 Running {len(variants)} variants × {len(tasks)} tasks × 3 repeats...")
    results = harness.run(show_progress=True)
    results.print_report()


def main():
    # A Windows console on a legacy code page cannot encode emoji: print '?' instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(
        description="Prompt A/B Testing Harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  prompt-ab run --config examples/support_tone.json
  prompt-ab list
  prompt-ab show --id exp_abc12345
  prompt-ab export --id exp_abc12345 --format json
  prompt-ab resume --id exp_abc12345 --retry-failed --budget 5
  prompt-ab quick
        """
    )
    parser.add_argument("--db", default="prompt_ab.db", help="Database path")

    subs = parser.add_subparsers(dest="command")

    p_run = subs.add_parser("run", help="Run an experiment from a config JSON")
    p_run.add_argument("--config", required=True, help="Path to experiment config JSON")
    p_run.add_argument("--output", help="Path for JSON output report")

    p_list = subs.add_parser("list", help="List all experiments")

    p_show = subs.add_parser("show", help="Show results for an experiment")
    p_show.add_argument("--id", required=True, help="Experiment ID")

    p_export = subs.add_parser("export", help="Export experiment results")
    p_export.add_argument("--id", required=True)
    p_export.add_argument("--format", default="json", choices=["json", "csv"])
    p_export.add_argument("--output", help="Output file path")

    p_delete = subs.add_parser("delete", help="Delete an experiment")
    p_delete.add_argument("--id", required=True)

    p_resume = subs.add_parser("resume", help="Continue a paused, interrupted or partly failed experiment")
    p_resume.add_argument("--id", required=True, help="Experiment ID")
    p_resume.add_argument("--retry-failed", action="store_true",
                          help="Also re-run failed runs (up to the experiment's max_run_attempts)")
    p_resume.add_argument("--budget", type=float,
                          help="New total budget in USD for the whole experiment, including what is already spent")
    p_resume.add_argument("--output", help="Path for JSON output report")

    p_quick = subs.add_parser("quick", help="Interactive quick setup")

    args = parser.parse_args()

    cmds = {
        "run": cmd_run, "list": cmd_list, "show": cmd_show,
        "export": cmd_export, "delete": cmd_delete, "quick": cmd_quick,
        "resume": cmd_resume,
    }

    if not args.command:
        parser.print_help()
        return

    cmds[args.command](args)


if __name__ == "__main__":
    main()
