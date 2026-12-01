"""The description of a study's search for an engine that asks a language model for candidates.

Such an engine needs the JSON form of a candidate (`candidate_document`, `parse_document`), a statement of the task
and its goal (`describe_task`), a description of a structure and its axes (`describe_structure`, `describe_axes`),
and, when no new training may run, the values its trainings have been trained with (`describe_trained_values`). The
recent rejections of a structure are read from the archive's view (`rejection_digest`), and what the run's findings
say about a structure's settings is `describe_advice`. The descriptions contain the study's structures, the ranges and
help texts of their arguments, the goal its author wrote, candidate values, reason names, search-pool aggregates, and
the statements of findings with the numbers they were computed from, and no benchmark item text or dataset text.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from steerability.algorithms.core.recipe import Choice, Interval, Text
from steerability.optimization.evaluation.result import compact, jsonable
from steerability.optimization.findings.channel import advice
from steerability.optimization.search.population import initial_population
from steerability.optimization.study import Candidate

if TYPE_CHECKING:
    from steerability.algorithms.core.recipe import Axis
    from steerability.optimization.evaluation.archive import ArchiveEntry, ArchiveView
    from steerability.optimization.study import Study

VALUES_CHARS = 300  # the longest candidate values a line of the rejection digest shows

ADVICE_HEADER = (
    "Findings are published results about some settings. They say where to look first. The results in the "
    "archive outrank them, and a candidate is judged by its evaluation alone."
)


def candidate_document(*, candidate: Candidate) -> str:
    """The JSON object `{"structure": ..., "values": ...}` of a candidate, with sorted keys.

    Args:
        candidate: The candidate.

    Returns:
        The JSON text, on one line.
    """
    document = {"structure": candidate.structure, "values": jsonable(value=dict(candidate.values))}
    return json.dumps(document, sort_keys=True)


def parse_document(*, text: str) -> Candidate:
    """The candidate of a JSON document, i.e., exactly one object with exactly the keys `structure` and `values`.

    Whether the candidate is valid is `Study.bind`'s decision.

    Args:
        text: The JSON text, with or without surrounding whitespace.

    Returns:
        The candidate.

    Raises:
        ValueError: If the text is not exactly one JSON object, the object has keys other than `"structure"` and
            `"values"`, or their values have the wrong type.
    """
    text = text.strip()
    try:
        value, end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The text does not start with a JSON object ({error}).") from error
    if text[end:].strip():
        raise ValueError("The text contains more than one JSON value.")
    if not isinstance(value, dict):
        raise ValueError(f"The JSON value is a {type(value).__name__}, not an object.")
    if set(value) != {"structure", "values"}:
        raise ValueError(f"The object must have exactly the keys 'structure' and 'values'; got {sorted(value)}.")
    if not isinstance(value["structure"], str) or not isinstance(value["values"], dict):
        raise ValueError("'structure' must be a string and 'values' an object.")
    return Candidate(structure=value["structure"], values=value["values"])


def describe_task(*, goal: str) -> str:
    """The paragraph that states what a candidate is, how it is scored, and what the behavior score measures.

    The goal is written by the study's author, and it is sent to a language model with the rest of the paragraph.
    It must therefore not contain benchmark item text.

    Args:
        goal: One or more sentences that state what the behavior score measures, e.g., "The behavior score measures
            how formal the reply reads."

    Returns:
        The paragraph.

    Raises:
        ValueError: If `goal` is not a non-empty string.
    """
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("goal must be a non-empty string that states what the behavior score measures.")
    return (
        "You propose steering configurations for a language model. Each candidate is a structure (a fixed "
        "arrangement of steering controls) and a value for each of the structure's free settings. A "
        "candidate is scored by how much it raises a behavior score above the unsteered model while the model's "
        "accuracy on capability benchmarks stays within a fixed margin of the unsteered model's, and a candidate "
        f"outside the margin scores 0. {goal.strip()}"
    )


def describe_structure(*, study: Study, structure: str) -> str:
    """One line that gives a structure's controls and the setting the evaluator solves, if any.

    Args:
        study: The study.
        structure: A key of `study.space`.

    Returns:
        The line.

    Raises:
        RecipeError: If the structure is unknown.
    """
    solved = study.solved_axis(structure=structure)
    template = study.space[structure]
    controls = ", ".join(
        _control(name=name, method=item.method) for name, item in zip(template.names, template.entries) if item.enabled
    )
    line = f"The structure `{structure}` contains the controls {controls}."
    if solved is not None:
        line += f" The evaluator solves `{solved.key}` for each candidate, and a program does not set it."
    return line


def describe_axes(*, study: Study, structure: str) -> str:
    """The lines that describe the proposer axes of a structure.

    Each line gives an axis path, its range, and the help text of the argument's `Args` field (or of its entry in
    the `Args` docstring). A shared axis gets a line of its own, followed by one line per member.

    Args:
        study: The study.
        structure: A key of `study.space`.

    Returns:
        The lines, joined by newlines, or an empty string for a structure without proposer axes.

    Raises:
        RecipeError: If the structure is unknown.
    """
    lines: list[str] = []
    for axis in study.proposer_axes(structure=structure).values():
        lines.extend(_describe_axis(study=study, structure=structure, axis=axis))
    return "\n".join(lines)


def describe_trained_values(*, trained: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """The lines that state the only values the training entries of a structure may take.

    Each line gives a training entry and the combinations of its settings that have been trained, as JSON objects.
    An entry without a trained combination is stated as such, since no candidate of the structure can then be
    evaluated.

    Args:
        trained: The `trained_values` of a structure.

    Returns:
        The lines, joined by newlines, or an empty string for a structure without training entries.
    """
    if not trained:
        return ""
    lines = [
        "No new training or merge may run, and the settings of each training entry take only the combinations it "
        "has been trained with:"
    ]
    for name, combinations in trained.items():
        if combinations:
            listed = "; ".join(json.dumps(jsonable(value=dict(combination))) for combination in combinations)
            lines.append(f"- `{name}`: {listed}")
        else:
            lines.append(f"- `{name}`: none has been trained, so no candidate of this structure can be evaluated")
    return "\n".join(lines)


def describe_advice(*, study: Study, view: ArchiveView, structure: str) -> str:
    """One paragraph on what the findings say about a structure's settings, or an empty string.

    The advice is taken at the structure's start candidate (the first member of `initial_population`), and the
    paragraph is `ADVICE_HEADER` followed by one line per piece of advice about a searched path (`Advice.line`), in
    the order of the advice. When two findings speak about one path, both lines are given. The lines contain the
    paths, values of their ranges, the statements' numbers, and the findings' ids, references, and limits.

    Args:
        study: The study.
        view: The view, whose `findings` and `facts` are read.
        structure: A key of `study.space`.

    Returns:
        The paragraph, or an empty string without findings on the view or without advice about a searched path.
    """
    if not view.findings:
        return ""
    start = initial_population(study=study, view=view, structures=[structure])[structure][0]
    lines = [f"- {item.line()}" for item in advice(study=study, view=view, candidate=start) if item.searched]
    return "\n".join([ADVICE_HEADER, *lines]) if lines else ""


def rejection_digest(*, view: ArchiveView, structure: str, limit: int) -> str:
    """The latest recorded rejections of a structure, newest first, one line each.

    Each line gives the candidate's values (cut at `VALUES_CHARS` characters), the reason, and the level and gain
    when the result's summary has them.

    Args:
        view: The archive's view.
        structure: A key of the study's space.
        limit: The largest number of lines; 0 lists none.

    Returns:
        The lines, joined by newlines, or an empty string when there is no rejection to list.
    """
    lines: list[str] = []
    for entry in reversed(view.entries):
        if len(lines) >= limit:
            break
        if entry.status == "rejected" and entry.structure == structure:
            lines.append(_rejection_line(entry=entry))
    return "\n".join(lines)


def shorten(*, text: str, limit: int) -> str:
    """The text, cut to `limit` characters with a trailing `...` when it is longer."""
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _rejection_line(*, entry: ArchiveEntry) -> str:
    """One line on a rejected archive entry: its values, reason, level, and gain."""
    line = f"{shorten(text=compact(value=dict(entry.values)), limit=VALUES_CHARS)} -> {entry.reason}"
    for key in ("level", "gain"):
        value = entry.summary.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            line += f", {key} {value:.3g}"
    return line


def _control(*, name: str, method: str) -> str:
    short = method.partition("/")[2]
    return f"`{name}`" if name == short else f"`{name}` ({short})"


def _field_help(*, method: str, argument: str) -> str:
    """The help text of an argument of a registered method, from its `Args` field or its docstring."""
    from steerability.algorithms.core.registry import resolve_method_key

    try:
        args_cls = resolve_method_key(key=method).control_cls.Args
    except Exception:
        return ""
    if args_cls is None:
        return ""
    for item in dataclasses.fields(args_cls):
        if item.name == argument and item.metadata.get("help"):
            return " ".join(str(item.metadata["help"]).split())
    docstring = inspect.getdoc(args_cls) or ""
    match = re.search(r"^Attributes:\s*$(.*?)(?=^\S|\Z)", docstring, re.M | re.S)
    if match is None:
        return ""
    lines: list[str] = []
    for line in match.group(1).splitlines():
        found = re.match(r"^\s{4}(\w+):\s*(.*)$", line)
        if found is not None:
            if lines:
                break
            if found.group(1) == argument:
                lines.append(found.group(2))
        elif lines and line.strip():
            lines.append(line.strip())
    return " ".join(" ".join(lines).split())


def _describe_range(*, member: Any) -> str:
    if isinstance(member, Choice):
        return "one of " + ", ".join(json.dumps(jsonable(value=value)) for value in member.values)
    if isinstance(member, Interval):
        kind = "an integer" if member.integer else "a number"
        scale = " (log scale)" if member.log else ""
        return f"{kind} from {member.low:g} to {member.high:g}{scale}"
    if isinstance(member, Text):
        return f"a string of at most {member.max_chars} characters"
    return repr(member)


def _describe_axis(*, study: Study, structure: str, axis: Axis) -> list[str]:
    template = study.space[structure]
    methods = dict(zip(template.names, (item.method for item in template.entries)))
    lines = []
    if axis.key.startswith("@"):
        members = ", ".join(f"`{path}`" for path in axis.members)
        if axis.continuous:
            lines.append(f"- `{axis.key}`: a fraction from 0 to 1 that moves {members} together.")
        else:
            lines.append(f"- `{axis.key}`: a position index from 0 to {axis.count - 1} that moves {members} together.")
    for path, member in axis.members.items():
        name, _, rest = path.partition(".")
        argument = re.split(r"[.\[]", rest, maxsplit=1)[0]
        help_text = _field_help(method=methods.get(name, ""), argument=argument)
        line = f"- `{path}`: {_describe_range(member=member)}."
        if axis.key.startswith("@"):
            line = f"  - `{path}` (member of `{axis.key}`): {_describe_range(member=member)}."
        lines.append(line + (f" {help_text}" if help_text else ""))
    return lines


__all__ = [
    "ADVICE_HEADER",
    "candidate_document",
    "describe_advice",
    "describe_axes",
    "describe_structure",
    "describe_task",
    "describe_trained_values",
    "parse_document",
    "rejection_digest",
    "shorten",
]
