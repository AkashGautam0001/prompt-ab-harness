# Prompt A/B Harness

A/B test prompt variants against each other. Every variant answers the same
tasks, an LLM judge scores the answers, and the harness tells you whether one
variant is better by enough, on enough tasks, to trust — or that it can't tell yet.

- **Fair judging:** with two variants, each pair of answers is judged twice with
  the order swapped, cancelling the judge's preference for whichever answer comes first.
- **Honest statistics:** variants are compared task by task (paired), repeats of one
  task count as one data point, and a winner needs a 95% confidence interval that excludes zero.
- **No fake data:** if the judge fails, that run has no score and the report says so.
- **Hard budget:** a call that could take spending past `budget_usd` is never made.
- **Resumable:** everything is stored in SQLite; an interrupted or paused experiment
  continues without paying again for finished work.

## Install

Requires Python 3.10+.

```bash
pip install -e .            # or: pip install -e ".[dev]" to run the tests
```

Credentials: run `ant auth login` (Anthropic CLI browser sign-in), or set `ANTHROPIC_API_KEY`.

## Quick start

```python
from prompt_ab_harness import ABTestHarness

harness = ABTestHarness.create("Concise vs step-by-step", repeats=2, budget_usd=1.0)
harness.add_variant("concise", "Answer in one sentence: {{task}}")
harness.add_variant("step_by_step", "Think step by step, then answer: {{task}}")
harness.add_tasks([
    "What is the difference between == and is in Python?",
    "Explain what a decorator is.",
    "What is the GIL and why does it exist?",
    "When should you use a generator instead of a list?",
    "What does async/await do?",
])

results = harness.run()
results.print_report()
results.export_json("results.json")
```

In Jupyter or another async context, use `await harness.arun()`.

Each template must contain `{{task}}`. Per variant you can also set `system_prompt`,
`model` and `max_tokens`.

## Command line

```bash
prompt-ab run    --config examples/support_tone.json --output results.json
prompt-ab list
prompt-ab show   --id exp_abc12345
prompt-ab export --id exp_abc12345 --format csv
prompt-ab resume --id exp_abc12345 [--retry-failed] [--budget 5]
prompt-ab delete --id exp_abc12345
prompt-ab quick                       # interactive setup
```

To use another database, put `--db PATH` before the command: `prompt-ab --db runs.db list`
(default: `prompt_ab.db` in the current folder).

### Config file

```json
{
  "name": "Customer Support Tone Test",
  "repeats": 2,
  "judge_model": "claude-haiku-4-5-20251001",
  "correct_bias": true,
  "max_concurrent": 3,
  "budget_usd": 2.0,
  "criteria": ["helpfulness", "clarity", "empathy", "professionalism"],
  "variants": [
    {"name": "formal", "system_prompt": "Be formal and precise.",
     "template": "Customer message: {{task}}", "model": "claude-haiku-4-5-20251001"},
    {"name": "empathetic", "system_prompt": "Acknowledge feelings first.",
     "template": "Customer message: {{task}}"}
  ],
  "tasks": [
    "My order hasn't arrived and it's been 3 weeks!",
    {"input": "I was charged twice.", "category": "billing", "expected_output": "Refund the duplicate charge."}
  ],
  "task_file": "more_tasks.txt"
}
```

`task_file` is optional: one task per line (`.txt`), or a JSON list of strings or
`{"input", "expected_output", "category"}` objects. See [examples/](examples/).

## How a winner is decided

The two highest-scoring variants are compared on the tasks both were scored on:

1. Each variant's repeats of a task are averaged into one score for that task.
2. At least 5 tasks must be scored for both variants (repeats don't count).
3. The mean per-task difference needs a 95% bootstrap confidence interval that excludes 0.
4. The paired effect size (d_z) must be at least 0.2 ("small").

Otherwise the result is **inconclusive**: the report names the leader but awards no win.
More tasks help far more than more repeats. With three or more variants only the top two
are tested, so treat the order of the rest as indicative.

## Cost, budget and failures

- Costs come from the price table in [prompt_ab_harness/core/pricing.py](prompt_ab_harness/core/pricing.py)
  (Anthropic list prices; no caching or batch discounts). Update it when prices change.
  A model missing from it is charged at the highest known rate, with a warning.
- `budget_usd` covers the whole experiment, judge calls included, across every resume.
  Each call first reserves its worst case, so parallel calls can't overspend together.
  When the budget is reached the experiment is **paused**; raise it with `resume --budget`.
- The Anthropic SDK retries rate limits, server errors, timeouts and dropped connections
  (`max_api_retries`, default 2). A run that still fails is recorded with its error;
  `resume --retry-failed` runs it again, at most `max_run_attempts` (default 3) times in total.
- A judge reply without a usable score is retried up to 3 times, then recorded as a failed
  evaluation: excluded from every statistic, counted in the report, re-judged on resume.
- The experiment ends as `completed`, `paused` (budget reached or interrupted) or `failed`
  (crashed, no run completed, or no scores), with the reason in the report.

## Sampling settings

`temperature`, `top_p` and `top_k` are not sent: the current Anthropic API version rejects
them on every model, so all calls use the default sampling. `add_variant(temperature=...)`
is still accepted for compatibility, but ignored with a warning.

## Architecture

```mermaid
flowchart TB
    subgraph entry["Entry points"]
        cli["prompt-ab CLI<br/>cli/main.py"]
        api["ABTestHarness<br/>core/harness.py"]
    end

    subgraph engine["Execution"]
        exec["ExperimentExecutor<br/>runner/executor.py"]
        judge["LLMJudge<br/>judge/llm_judge.py"]
        budget["CostTracker<br/>runner/budget.py"]
        pricing["Price table<br/>core/pricing.py"]
    end

    subgraph results["Results"]
        stats["ExperimentAnalyser<br/>analysis/stats.py"]
        report["Terminal report, JSON, CSV<br/>cli/display.py"]
    end

    claude{{"Anthropic Messages API"}}
    db[("SQLite database<br/>storage/database.py")]

    cli --> api
    api -->|"saves experiment, variants, tasks"| db
    api -->|"run / resume"| exec
    exec -->|"variant prompts"| claude
    exec -->|"completed runs to score"| judge
    judge -->|"judge prompts"| claude
    exec -.->|"reserve, then settle cost"| budget
    judge -.->|"reserve, then settle cost"| budget
    budget -.-> pricing
    exec <-->|"runs, evaluations, status"| db
    api -->|"analyse"| stats
    stats -->|"reads scores"| db
    stats --> report
```

`core/models.py` holds the data classes (Variant, Task, Run, Evaluation, ExperimentConfig)
that every component passes around.

### How one experiment runs

1. **Set up.** `create()`, `add_variant()` and `add_tasks()` save the experiment to SQLite
   straight away, so nothing lives only in memory.
2. **Plan.** The executor creates one *pending* run per variant × task × repeat. On resume
   it only creates the runs that are missing, and picks up the ones still pending.
3. **Generate.** Each pending run reserves its worst-case cost, calls the API (the SDK retries
   rate limits, server errors and timeouts) and saves the answer as *completed* or *failed*.
   A run the budget can't cover is not called and stays *pending*.
4. **Judge.** Every completed run without a real score is judged. With two variants, both
   answers to a task are judged together, twice, with their order swapped; otherwise each
   answer is judged alone. A judge failure is saved as a *failed* evaluation, never as a score.
5. **Close.** The experiment is marked *completed*, *paused* (budget reached or interrupted)
   or *failed*, with the reason.
6. **Analyse.** Scores are averaged per task, the top two variants are compared task by task,
   and the report is built from what is in the database. `show` and `export` redo this step
   at any time without calling the API.

### What is stored

```mermaid
erDiagram
    EXPERIMENTS ||--o{ VARIANTS : "has"
    EXPERIMENTS ||--o{ TASKS : "has"
    EXPERIMENTS ||--o{ RUNS : "has"
    VARIANTS ||--o{ RUNS : "answers with"
    TASKS ||--o{ RUNS : "answered in"
    RUNS ||--o{ EVALUATIONS : "scored by"

    EXPERIMENTS {
        text id PK
        text status "pending, running, paused, completed, failed"
        text config_json
        real judge_cost_usd
    }
    RUNS {
        text id PK
        int repeat_index
        text status "pending, completed, failed"
        text response
        int input_tokens
        int output_tokens
        int attempts
    }
    EVALUATIONS {
        text id PK
        text run_id FK
        real score
        int bias_corrected
        text status "completed, failed"
        text error
    }
```

## Development

```bash
pip install -e ".[dev]"
python -m pytest            # no API key needed; the API is faked
```

Layout:

```
prompt_ab_harness/
  core/       public API (harness.py), data models, prices
  runner/     async execution, budget tracking
  judge/      LLM judge prompts and parsing
  analysis/   statistics and winner decision
  storage/    SQLite persistence (old databases are upgraded on open)
  cli/        `prompt-ab` command and terminal report
tests/        test suite
examples/     example configs and usage.py (`python examples/usage.py noapi` needs no key)
```
