"""Findings: published results that say where to look in a study's space.

A finding (`Finding`) reads a template entry's arguments and facts resolved on the base model and the fit data, and
it states a value with a range, or a verdict, about one argument (`Statement`). `advise_space` gives what the findings
say about a space before a study exists, as one `Advice` per finding and path. A finding reads no benchmark item, no
evidence, and no archive. `LoRACapacity` is the rank at which a LoRA adapter's capacity equals the size of its
training data. In a run (`run_study(findings=...)`), the session records what the findings said at the start, and
`finding_report` sets each piece of advice next to what the archive holds for its path.
"""
from steerability.optimization.findings.contract import Advice, Finding, Statement
from steerability.optimization.findings.lora_capacity import LoRACapacity
from steerability.optimization.findings.record import FindingReport, finding_report

__all__ = ["Advice", "Finding", "FindingReport", "LoRACapacity", "Statement", "finding_report"]
