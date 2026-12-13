"""
cli/display.py — Rich Terminal Display
═══════════════════════════════════════
WHY INVEST IN DISPLAY:
  A tool used daily needs a good interface.
  "It works" and "it's pleasant to use" are both requirements.
  Rich formatting isn't vanity — it makes results scannable in seconds.
  You find the winner faster. You spot anomalies faster.
"""

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.rule import Rule
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich import box

console = Console()

SEVERITY_COLORS = {
    "negligible": "dim",
    "small": "yellow",
    "medium": "cyan",
    "large": "green bold",
}

SCORE_COLORS = {
    (0, 4):   "red",
    (4, 6):   "yellow",
    (6, 8):   "cyan",
    (8, 10):  "green",
    (10, 11): "green bold",
}

def _score_color(score: float) -> str:
    for (lo, hi), color in SCORE_COLORS.items():
        if lo <= score < hi:
            return color
    return "white"

def _icon(fancy: str, plain: str) -> str:
    """fancy if the output can encode it, else plain. A Windows console on a
    legacy code page (cp1252) cannot print emoji or block characters, and
    writing them there raises UnicodeEncodeError."""
    try:
        fancy.encode(console.encoding or "utf-8")
        return fancy
    except (UnicodeEncodeError, LookupError):
        return plain

def _score_bar(score: float, width: int = 20) -> str:
    filled = int((score / 10) * width)
    return _icon("█", "#") * filled + _icon("░", ".") * (width - filled)

def _effect_text(analysis: dict) -> str:
    d = analysis.get("effect_size_d")
    if d is None:
        return "paired d_z: not finite — every task differs by the same amount"
    return f"paired d_z = {d:.2f}"


def print_experiment_report(results):
    """Print the full experiment report to the terminal."""
    from prompt_ab_harness.core.models import WinReason

    console.print()
    console.rule(f"[bold cyan]{_icon('📊 ', '')}A/B Test Report: {results.experiment_name}[/bold cyan]")
    console.print(f"[dim]Experiment ID: {results.experiment_id}[/dim]\n")

    # ── STATUS WARNING ───────────────────────────────────────────────────────
    exp_info = results.raw_report.get("experiment", {})
    status = exp_info.get("status", "")
    if status and status != "completed":
        color = "red" if status == "failed" else "yellow"
        console.print(Panel(
            f"[bold {color}]Experiment {status.upper()}[/bold {color}]\n"
            f"{exp_info.get('status_reason', '')}",
            border_style=color,
        ))

    # ── WINNER PANEL ─────────────────────────────────────────────────────────
    if results.winner:
        if results.is_conclusive():
            winner_text = (
                f"[bold green]{_icon('🏆 ', '')}WINNER: {results.winner.variant_name}[/bold green]\n"
                f"[green]{results.analysis.get('conclusion', '')}[/green]\n"
                f"Effect size: [bold]{results.analysis.get('effect_size', 'unknown')}[/bold] "
                f"({_effect_text(results.analysis)})"
            )
            border = "green"
        else:
            winner_text = (
                f"[yellow]{_icon('⚖️ ', '')}INCONCLUSIVE: {results.winner.variant_name} leads but not significantly[/yellow]\n"
                f"[dim]{results.analysis.get('conclusion', '')}[/dim]"
            )
            border = "yellow"
        console.print(Panel(winner_text, border_style=border, padding=(0, 2)))
    console.print()

    # ── VARIANT COMPARISON TABLE ──────────────────────────────────────────────
    table = Table(
        title="[bold]Variant Comparison[/bold]",
        box=box.ROUNDED,
        border_style="cyan",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Variant",    style="bold",  min_width=15)
    table.add_column("Mean Score", justify="center", min_width=12)
    table.add_column("Score Bar",  min_width=22)
    table.add_column("±StdDev",    justify="center")
    table.add_column("95% CI",     justify="center", min_width=14)
    table.add_column("Win Rate",   justify="center")
    table.add_column("Tasks/Runs", justify="center")
    table.add_column("Tokens",     justify="right")
    table.add_column("Cost",       justify="right")

    for i, r in enumerate(results.variant_results):
        # Only a statistically supported winner gets the trophy.
        is_winner = (results.winner and results.is_conclusive()
                     and r.variant_id == results.winner.variant_id)
        color = _score_color(r.mean_score)
        prefix = _icon("🏆 ", "* ") if is_winner else "   "
        bar = _score_bar(r.mean_score)
        ci_lo, ci_hi = r.confidence_interval
        name_style = "bold green" if is_winner else "white"

        table.add_row(
            f"[{name_style}]{prefix}{r.variant_name}[/{name_style}]",
            f"[{color}]{r.mean_score:.2f}/10[/{color}]",
            f"[{color}]{bar}[/{color}]",
            f"[dim]±{r.std_score:.2f}[/dim]",
            f"[dim][{ci_lo:.2f}, {ci_hi:.2f}][/dim]",
            f"[cyan]{r.win_rate:.0%}[/cyan]",
            f"[dim]{r.task_count}/{r.run_count}[/dim]",
            f"[dim]{r.total_tokens:,}[/dim]",
            f"[dim]${r.total_cost_usd:.4f}[/dim]",
        )

    console.print(table)
    console.print()

    # ── CRITERIA BREAKDOWN ────────────────────────────────────────────────────
    if results.variant_results and results.variant_results[0].criteria_means:
        crit_table = Table(
            title="[bold]Score by Criterion[/bold]",
            box=box.SIMPLE,
            border_style="dim",
        )
        crit_table.add_column("Criterion", style="dim", min_width=14)
        for r in results.variant_results:
            crit_table.add_column(r.variant_name, justify="center", min_width=10)

        criteria = list(results.variant_results[0].criteria_means.keys())
        for crit in criteria:
            row = [crit.capitalize()]
            scores = [r.criteria_means.get(crit, 0) for r in results.variant_results]
            best_score = max(scores)
            for score in scores:
                color = _score_color(score)
                bold = " bold" if score == best_score else ""
                row.append(f"[{color}{bold}]{score:.1f}[/{color}{bold}]")
            crit_table.add_row(*row)
        console.print(crit_table)
        console.print()

    # ── CATEGORY BREAKDOWN ────────────────────────────────────────────────────
    all_cats = set()
    for r in results.variant_results:
        all_cats.update(r.category_scores.keys())
    all_cats.discard("general")

    if all_cats:
        cat_table = Table(
            title="[bold]Score by Category[/bold]",
            box=box.SIMPLE,
            border_style="dim",
        )
        cat_table.add_column("Category", style="dim", min_width=14)
        for r in results.variant_results:
            cat_table.add_column(r.variant_name, justify="center", min_width=10)

        for cat in sorted(all_cats):
            row = [cat.capitalize()]
            scores = [r.category_scores.get(cat, 0) for r in results.variant_results]
            best = max(scores) if scores else 0
            for score in scores:
                color = _score_color(score)
                bold = " bold" if score == best else ""
                row.append(f"[{color}{bold}]{score:.1f}[/{color}{bold}]")
            cat_table.add_row(*row)
        console.print(cat_table)
        console.print()

    # ── COST AND PERFORMANCE SUMMARY ─────────────────────────────────────────
    cost = results.raw_report.get("cost_summary", {})
    failed_evals = cost.get("failed_evaluations", 0)
    if failed_evals:
        console.print(Panel(
            f"[bold red]{failed_evals} evaluation(s) failed[/bold red] — the judge returned no usable "
            f"score. Those runs are left out of every number above.",
            border_style="red",
        ))
    console.print(Panel(
        f"[dim]Total runs: {cost.get('total_runs', 0)} | "
        f"Total tokens: {cost.get('total_tokens', 0):,} | "
        f"Failed runs: {cost.get('failed_runs', 0)} | "
        f"Pending runs: {cost.get('pending_runs', 0)} | "
        f"Avg latency: {cost.get('avg_latency_ms', 0):.0f}ms\n"
        f"Cost: ${cost.get('total_cost_usd', 0):.4f} "
        f"(runs ${cost.get('run_cost_usd', 0):.4f} + judge ${cost.get('judge_cost_usd', 0):.4f})[/dim]",
        title="[dim]Experiment Stats[/dim]",
        border_style="dim",
    ))
    console.print()


def print_experiment_list(experiments: list[dict]):
    """Print a list of all experiments in the database."""
    if not experiments:
        console.print("[dim]No experiments found.[/dim]")
        return

    table = Table(
        title="[bold]Saved Experiments[/bold]",
        box=box.ROUNDED,
        border_style="cyan",
    )
    table.add_column("ID",          style="dim", min_width=12)
    table.add_column("Name",        style="bold", min_width=20)
    table.add_column("Status",      justify="center")
    table.add_column("Variants",    justify="center")
    table.add_column("Tasks",       justify="center")
    table.add_column("Completed",   justify="center")
    table.add_column("Created",     style="dim")

    status_colors = {
        "completed": "green", "running": "cyan",
        "pending": "yellow",  "failed": "red",
    }

    for exp in experiments:
        import datetime
        created = datetime.datetime.fromtimestamp(exp.get("created_at", 0)).strftime("%Y-%m-%d %H:%M")
        status = exp.get("status", "?")
        color = status_colors.get(status, "white")
        run_pct = ""
        if exp.get("run_count", 0):
            pct = exp.get("completed_runs", 0) / exp["run_count"] * 100
            run_pct = f" ({pct:.0f}%)"

        table.add_row(
            exp["id"][:12],
            exp["name"],
            f"[{color}]{status}[/{color}]",
            str(exp.get("variant_count", 0)),
            str(exp.get("task_count", 0)),
            f"{exp.get('completed_runs', 0)}/{exp.get('run_count', 0)}{run_pct}",
            created,
        )
    console.print(table)


def make_progress_bar() -> Progress:
    """Returns a Rich progress bar for live run tracking."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )
