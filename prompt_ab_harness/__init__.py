"""
prompt_ab_harness — A/B test prompt variants with an LLM judge.

    from prompt_ab_harness import ABTestHarness

    harness = ABTestHarness.create("My Experiment")
    harness.add_variant("concise", "Answer in one sentence: {{task}}")
    harness.add_variant("detailed", "Think step by step, then answer: {{task}}")
    harness.add_tasks(["What is Python?", "Explain async/await"])
    harness.run().print_report()
"""

__version__ = "0.1.0"

from prompt_ab_harness.core.harness import ABTestHarness, ExperimentResults

__all__ = ["ABTestHarness", "ExperimentResults", "__version__"]
