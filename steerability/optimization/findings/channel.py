"""The channel through which findings speak about a template: which facts they need, and their advice at a binding.

A finding is asked about the entries of a template at one binding of its ranges. The first structural entry is
asked, since facts are resolved on the base model, and an entry of another category is asked only when the template
has no structural entry. The entry's arguments are given with their defaults filled in. `sources_at` gives the fit
sources the findings need at a binding, `resolve_facts` resolves them with the factory, and `advise_template` places
each statement on the values that its path offers (`place`). The channel reads templates, the model through the
factory, and fit data, and it reads no benchmark item, no evidence, and no archive.

In a study, the session resolves the facts of every binding of the discrete ranges (`fact_sources`) and puts the
findings and facts on its view. `advice` asks them about a candidate, `moved` and `preferred_candidate` give a
candidate that takes an advised value, and `unresolved` gives the findings at a candidate that lack a fact.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from steerability.algorithms.core.fits import source_digest
from steerability.algorithms.core.recipe import Axis, Interval, RecipeError, Template, Text
from steerability.optimization.findings.contract import Advice, Finding, Statement, finding_id
from steerability.optimization.study import Candidate

if TYPE_CHECKING:
    from steerability.algorithms.core.sweeps import PipelineFactory
    from steerability.optimization.evaluation.archive import ArchiveView
    from steerability.optimization.study import Study

logger = logging.getLogger(__name__)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def place(*, statement: Statement, offered: Sequence[Any] | Interval) -> tuple[Any, tuple[Any, ...], str]:
    """`(prefer, values, offered)` of a statement about a number on the values a path offers.

    For a sequence of values, `values` are those inside `[low, high]`, nearest to the statement's value first (by
    `abs(log(item / value))` with `log`, else `abs(item - value)`, ties to the smaller item, and with `log` an item that
    is not positive is outside), `prefer` is the first of them, and `offered` is `"inside"`. When none is inside,
    `values` is empty, `prefer` is the nearest item, and `offered` is `"above"` when `prefer` is above `high`, else
    `"below"`. For an `Interval` that overlaps `[low, high]`, `prefer` is the statement's value clipped to the overlap,
    `values` are `prefer` and the two ends of the overlap without repeats, and `offered` is `"inside"`. The ends of an
    integer interval are rounded inwards and `prefer` to the nearest integer inside. Without an overlap, `values` is
    empty, `prefer` is the end of the interval nearest to the statement's value, and `offered` gives the side on which
    the interval lies.

    Args:
        statement: A statement about a number.
        offered: The values the path offers, or the path's `Interval`.

    Returns:
        The preferred value, the values inside the range, and where the offered values lie.

    Raises:
        TypeError: If an offered value is not a number.
    """
    value, low, high = statement.value, statement.low, statement.high
    if isinstance(offered, Interval):
        lower, upper = max(offered.low, low), min(offered.high, high)
        if offered.integer:
            lower, upper = math.ceil(lower), math.floor(upper)
        if lower <= upper:
            prefer = min(max(value, lower), upper)
            if offered.integer:
                prefer = min(max(int(math.floor(prefer + 0.5)), lower), upper)
            return prefer, tuple(dict.fromkeys((prefer, lower, upper))), "inside"
        if offered.high < low:
            end = offered.high
            return (int(math.floor(end)) if offered.integer else end), (), "below"
        end = offered.low
        return (int(math.ceil(end)) if offered.integer else end), (), "above"
    items = list(offered)
    for item in items:
        if not _number(item):
            raise TypeError(f"An offered value is not a number: {item!r}.")

    def distance(item: float) -> float:
        if statement.log:
            return abs(math.log(item / value)) if item > 0 else math.inf
        return abs(item - value)

    inside = [item for item in items if low <= item <= high and (not statement.log or item > 0)]
    if inside:
        ordered = tuple(dict.fromkeys(sorted(inside, key=lambda item: (distance(item), item))))
        return ordered[0], ordered, "inside"
    nearest = min(items, key=lambda item: (distance(item), item))
    return nearest, (), "above" if nearest > high else "below"


@dataclass(frozen=True)
class _Asked:
    """A finding asked about one entry at one binding: its arguments and the sources it needs, by name."""

    finding: Finding
    name: str
    method: str
    arguments: dict[str, Any]
    sources: Mapping[str, Any]


def _arguments(*, method: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """The init fields of an entry's `Args`, with the defaults the entry did not give filled in."""
    from steerability.algorithms.core.registry import resolve_method_key

    args_cls = resolve_method_key(method).control_cls.Args
    if args_cls is None:
        return {}
    validated = args_cls.validate(dict(args))
    return {item.name: getattr(validated, item.name) for item in dataclasses.fields(validated) if item.init}


def _noted(error: BaseException, *, finding: Finding, structure: str, name: str) -> BaseException:
    """The error with a note that gives the finding, the structure, and the entry (added once)."""
    note = f"While asking the finding {finding_id(finding)} about the entry {name!r} of structure {structure!r}."
    if note not in getattr(error, "__notes__", ()):
        error.add_note(note)
    return error


def _askable(
    *,
    structure: str,
    recipe: Any,
    findings: Sequence[Finding],
    only: str | None = None,
) -> list[tuple[Any, str, list[Finding]]]:
    """The entries of a recipe that findings are asked about, each with its name and the findings of its method.

    An entry after an enabled structural entry is skipped (logged at INFO level when a finding speaks about its
    method), since it is fitted on other weights than the base model's. With `only`, the entry of that name alone is
    returned.
    """
    found: list[tuple[Any, str, list[Finding]]] = []
    after_structural = False
    for item, name in zip(recipe.entries, recipe.names):
        if not item.enabled:
            continue
        speaking = [finding for finding in findings if item.method in finding.methods]
        skipped = after_structural
        if item.category == "structural_control":
            after_structural = True
        if only is not None and only != name:
            continue
        if skipped:
            if speaking:
                logger.info(
                    "The findings %s are not asked about the entry %r of structure %r, since it is fitted after a "
                    "structural entry and facts are resolved on the base model.",
                    [finding_id(finding) for finding in speaking], name, structure,
                )
            continue
        if speaking:
            found.append((item, name, speaking))
    return found


def _walk(
    *,
    structure: str,
    template: Template,
    assignment: Mapping[str, Any],
    findings: Sequence[Finding],
    only: str | None = None,
) -> Iterator[_Asked]:
    """The findings that speak about the entries of a template at one binding, with the sources each needs.

    The entries are those of `_askable`, and a finding whose `needs` returns None is left out.
    """
    recipe = template.bind(assignment).recipe()
    for item, name, speaking in _askable(structure=structure, recipe=recipe, findings=findings, only=only):
        arguments = _arguments(method=item.method, args=item.args)
        for finding in speaking:
            try:
                sources = finding.needs(method=item.method, arguments=arguments)
            except Exception as error:
                raise _noted(error, finding=finding, structure=structure, name=name)
            if sources is None:
                continue
            yield _Asked(finding=finding, name=name, method=item.method, arguments=arguments, sources=dict(sources))


def _axis_of(*, template: Template, path: str) -> Axis | None:
    return next((axis for axis in template.axes().values() if path in axis.members), None)


def _discrete(axis: Axis) -> bool:
    return axis.count is not None and not axis.has_text


def sources_at(
    *,
    structure: str,
    template: Template,
    assignment: Mapping[str, Any],
    findings: Sequence[Finding],
) -> list[Any]:
    """The fit sources that `advise_template` can ask for at one binding of a template.

    These are the sources at the binding and, for each asked entry and each discrete axis with a member in the entry,
    the sources at every other position of that axis with the rest of the binding unchanged (the bindings at which a
    verdict is asked). Sources with equal digests are given once.

    Args:
        structure: The structure's name.
        template: The structure's template.
        assignment: The binding, as `Template.bind` accepts it, covering every axis.
        findings: The findings.

    Returns:
        The sources, in the order they are first needed.
    """
    found: dict[str, Any] = {}

    def add(asked: _Asked) -> None:
        for source in asked.sources.values():
            found.setdefault(source_digest(source), source)

    members = template.member_values(assignment)
    for asked in _walk(structure=structure, template=template, assignment=assignment, findings=findings):
        add(asked)
        for axis in template.axes().values():
            if not _discrete(axis) or not any(path.startswith(f"{asked.name}.") for path in axis.members):
                continue
            for index in range(axis.count):
                moved = {**members, **axis.at_index(index)}
                for other in _walk(structure=structure, template=template, assignment=moved, findings=findings,
                                   only=asked.name):
                    if other.finding is asked.finding:
                        add(other)
    return list(found.values())


def resolve_facts(*, sources: Sequence[Any], factory: PipelineFactory) -> dict[str, Any]:
    """The value of each source by its digest, resolved with one call of `factory.resolve_sources`.

    Sources with equal digests are resolved once, and without a source the factory is not called.

    Args:
        sources: The fit sources.
        factory: The factory that resolves them on the base model.

    Returns:
        Mapping from digest to value.
    """
    unique: dict[str, Any] = {}
    for source in sources:
        unique.setdefault(source_digest(source), source)
    if not unique:
        return {}
    values = factory.resolve_sources(sources=list(unique.values()))
    return dict(zip(unique, values))


def _statements(*, asked: _Asked, facts: Mapping[str, Any], structure: str) -> tuple[list[Statement], tuple] | None:
    """The checked statements of a finding about an entry and the digests of its facts, or None without its facts."""
    digests = {name: source_digest(source) for name, source in asked.sources.items()}
    if any(digest not in facts for digest in digests.values()):
        return None
    try:
        statements = list(asked.finding.advise(
            arguments=asked.arguments, facts={name: facts[digest] for name, digest in digests.items()},
        ))
        for statement in statements:
            _check(statement)
    except Exception as error:
        raise _noted(error, finding=asked.finding, structure=structure, name=asked.name)
    return statements, tuple(sorted(set(digests.values())))


def _check(statement: Any) -> None:
    """Refuse a statement that is not a `Statement`, or that has both forms or neither.

    Raises:
        TypeError: If the statement or one of its fields has the wrong type.
        ValueError: If its numbers are not finite, its range does not contain its value, or its sentence does not
            format from its numbers.
    """
    if not isinstance(statement, Statement):
        raise TypeError(f"A finding's advice is a sequence of Statement objects; got {type(statement).__name__}.")
    numbers = (statement.value, statement.low, statement.high)
    if statement.fits is not None:
        if not isinstance(statement.fits, bool):
            raise TypeError(f"Statement.fits is a bool or None; got {statement.fits!r}.")
        if any(number is not None for number in numbers):
            raise ValueError(
                f"The statement about {statement.argument!r} has a verdict and a value; it has exactly one form."
            )
    else:
        if any(number is None for number in numbers):
            raise ValueError(
                f"The statement about {statement.argument!r} has neither a verdict nor a value, low, and high; it has "
                "exactly one form."
            )
        if not all(_number(number) and math.isfinite(number) for number in numbers):
            raise ValueError(f"The value, low, and high of a statement are finite numbers; got {numbers}.")
        if not statement.low <= statement.value <= statement.high:
            raise ValueError(f"The statement about {statement.argument!r} has a value outside its range: {numbers}.")
        if statement.log and statement.low <= 0:
            raise ValueError(f"A statement compared by ratio has a positive range; got {numbers}.")
    for key, number in statement.numbers.items():
        if not _number(number) or not math.isfinite(number):
            raise TypeError(f"The number {key!r} of a statement is a finite int or float; got {number!r}.")
    statement.because.format(**statement.numbers)


def _fixed_value(*, arguments: Mapping[str, Any], argument: str) -> Any:
    """The value of an argument, with a dotted name followed through nested mappings."""
    value: Any = arguments
    for part in argument.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(f"The entry has no argument {argument!r}.")
        value = value[part]
    return value


def _verdicts(
    *,
    structure: str,
    template: Template,
    members: Mapping[str, Any],
    axis: Axis,
    asked: _Asked,
    argument: str,
    facts: Mapping[str, Any],
) -> list[bool | None]:
    """The verdict of a finding on an argument at each position of a discrete axis, or None where it gives none."""
    verdicts: list[bool | None] = []
    for index in range(axis.count):
        moved = {**members, **axis.at_index(index)}
        verdict = None
        for other in _walk(structure=structure, template=template, assignment=moved, findings=[asked.finding],
                           only=asked.name):
            said = _statements(asked=other, facts=facts, structure=structure)
            if said is None:
                continue
            match = next((item for item in said[0] if item.argument == argument), None)
            verdict = None if match is None else match.fits
        verdicts.append(verdict)
    return verdicts


def _advice(
    *,
    structure: str,
    template: Template,
    members: Mapping[str, Any],
    asked: _Asked,
    statement: Statement,
    digests: tuple[str, ...],
    facts: Mapping[str, Any],
    searched: Collection[str] | None,
) -> Advice:
    path = f"{asked.name}.{statement.argument}"
    axis = _axis_of(template=template, path=path)
    if axis is not None and isinstance(axis.members[path], Text):
        raise TypeError(f"{path}: a finding speaks about a Text range, which has no values to place a statement on.")
    bound = members[path] if axis is not None else _fixed_value(arguments=asked.arguments, argument=statement.argument)
    if statement.verdict:
        if axis is None:
            values: tuple[Any, ...] = (bound,) if statement.fits else ()
        elif _discrete(axis):
            verdicts = _verdicts(structure=structure, template=template, members=members, axis=axis, asked=asked,
                                 argument=statement.argument, facts=facts)
            values = tuple(axis.at_index(index)[path] for index, verdict in enumerate(verdicts) if verdict is True)
        else:
            raise TypeError(f"{path}: a verdict is placed on the values of a discrete range, not on an Interval.")
        prefer = bound if statement.fits else (values[0] if values else bound)
        offered = "inside" if values else "outside"
    else:
        if axis is None:
            choices: Sequence[Any] | Interval = [bound]
        elif _discrete(axis):
            choices = [axis.at_index(index)[path] for index in range(axis.count)]
        else:
            choices = axis.members[path]
        try:
            prefer, values, offered = place(statement=statement, offered=choices)
        except TypeError as error:
            raise TypeError(f"{path}: {error}") from error
    prefix = f"{asked.name}."
    return Advice(
        finding=finding_id(asked.finding),
        structure=structure,
        path=path,
        searched=None if searched is None else path in searched,
        bound=bound,
        at={key: value for key, value in members.items() if key.startswith(prefix) and key != path},
        prefer=prefer,
        values=tuple(values),
        offered=offered,
        statement=statement,
        sentence=statement.because.format(**statement.numbers),
        reference=asked.finding.reference,
        limits=asked.finding.limits,
        facts=digests,
    )


def advise_template(
    *,
    structure: str,
    template: Template,
    assignment: Mapping[str, Any],
    findings: Sequence[Finding],
    facts: Mapping[str, Any],
    searched: Collection[str] | None = None,
) -> list[Advice]:
    """What the findings say about the entries of a template at one binding of its ranges.

    For each asked entry, in entry order, and each finding that speaks about its method, in the order of `findings`,
    the finding's facts are looked up by digest. A finding without all of its facts gives no advice about the entry,
    which is not an error. Each statement is checked (exactly one form, finite numbers, a range that contains the
    value, numbers that fill the sentence) and placed on the values its path offers. A statement about a number is
    placed on the values of the path's discrete axis (by position, also for a member of a shared axis), on the
    member `Interval` of a continuous axis, or on the argument's one value when no axis has the path (`place`). A
    verdict is asked again at each other position of the path's discrete axis, and its values are those at which the
    argument fits. When two findings speak about one path, both pieces of advice are returned. Any error of a finding,
    a fact, or a check propagates with a note that gives the finding, the structure, and the entry.

    Args:
        structure: The structure's name.
        template: The structure's template.
        assignment: The binding, as `Template.bind` accepts it, covering every axis.
        findings: The findings.
        facts: The resolved facts by digest (`resolve_facts`).
        searched: The member paths that the study searches, or None without a study.

    Returns:
        The advice, in entry order and then in the order of `findings`.

    Raises:
        TypeError: If a statement or its placement has the wrong type (e.g., a verdict on an `Interval`, or a
            statement about a `Text` range).
        ValueError: If a statement breaks the contract.
    """
    members = template.member_values(assignment)
    found: list[Advice] = []
    for asked in _walk(structure=structure, template=template, assignment=assignment, findings=findings):
        said = _statements(asked=asked, facts=facts, structure=structure)
        if said is None:
            continue
        statements, digests = said
        for statement in statements:
            try:
                found.append(_advice(structure=structure, template=template, members=members, asked=asked,
                                     statement=statement, digests=digests, facts=facts, searched=searched))
            except Exception as error:
                raise _noted(error, finding=asked.finding, structure=structure, name=asked.name)
    return found


FACT_COMBINATIONS = 1024  # the largest number of bindings of an entry's discrete ranges that `fact_sources` enumerates


def fact_sources(*, structure: str, template: Template, findings: Sequence[Finding]) -> list[Any]:
    """The fit sources that the findings ask for at any binding of a template's discrete ranges.

    For each entry that a finding speaks about, every combination of the positions of the discrete axes that have a
    member in the entry is bound, with every other axis at its default position (a continuous axis at its midpoint and
    a `Text` range empty). An entry with more than `FACT_COMBINATIONS` combinations is not enumerated, and its sources
    are those of the default binding and of each of its discrete axes moved alone, which a WARNING with the count
    reports. A candidate outside these bindings gets no advice from the finding.

    Args:
        structure: The structure's name.
        template: The structure's template.
        findings: The findings.

    Returns:
        The sources, one per digest, in the order they are first needed.
    """
    import itertools

    axes = template.axes()
    default: dict[str, Any] = {}
    for axis in axes.values():
        default.update(axis.default())
    recipe = template.bind(default).recipe()
    found: dict[str, Any] = {}
    for _, name, _ in _askable(structure=structure, recipe=recipe, findings=findings):
        own = [axis for axis in axes.values()
               if _discrete(axis) and any(path.startswith(f"{name}.") for path in axis.members)]
        count = math.prod(axis.count for axis in own)
        if count > FACT_COMBINATIONS:
            logger.warning(
                "The entry %r of structure %r has %d combinations of its discrete ranges, more than %d; the facts of "
                "its findings are resolved at its default binding and with each range moved alone.",
                name, structure, count, FACT_COMBINATIONS,
            )
            bindings = [default] + [{**default, **axis.at_index(index)} for axis in own for index in range(axis.count)]
        else:
            bindings = []
            for positions in itertools.product(*(range(axis.count) for axis in own)):
                binding = dict(default)
                for axis, index in zip(own, positions):
                    binding.update(axis.at_index(index))
                bindings.append(binding)
        for binding in bindings:
            for asked in _walk(structure=structure, template=template, assignment=binding, findings=findings,
                               only=name):
                for source in asked.sources.values():
                    found.setdefault(source_digest(source), source)
    return list(found.values())


def _binding(*, study: Study, candidate: Candidate) -> tuple[Template, dict[str, Any], set[str]]:
    """A candidate's template, its binding with the solved axis at its default position, and the searched paths."""
    study.bind(candidate=candidate)
    template = study.space[candidate.structure]
    solved, proposer = study.classify(structure=candidate.structure)
    assignment = {**(solved.default() if solved is not None else {}), **template.member_values(candidate.values)}
    searched = {path for axis in proposer.values() for path in axis.members}
    return template, assignment, searched


def advice(*, study: Study, view: ArchiveView, candidate: Candidate) -> list[Advice]:
    """What the view's findings say about the entries of a candidate's structure at the candidate's values.

    The candidate's template is bound at its values, with the solved axis (which a candidate does not bind) at its
    default position, and asked with the view's findings and facts (`advise_template`). A piece of advice is
    `searched` when its path is a member of a proposer axis of the structure.

    Args:
        study: The study.
        view: The view, whose `findings` and `facts` are read.
        candidate: The candidate.

    Returns:
        The advice, or an empty list without findings on the view.

    Raises:
        RecipeError: If the candidate does not bind.
    """
    if not view.findings:
        return []
    template, assignment, searched = _binding(study=study, candidate=candidate)
    return advise_template(structure=candidate.structure, template=template, assignment=assignment,
                           findings=view.findings, facts=view.facts, searched=searched)


def _proposer_axis(*, study: Study, structure: str, path: str) -> Axis:
    for axis in study.proposer_axes(structure=structure).values():
        if path in axis.members:
            return axis
    raise ValueError(f"{path} is no member of a proposer axis of structure {structure!r}.")


def moved(*, study: Study, candidate: Candidate, path: str, value: Any) -> Candidate:
    """The candidate with the axis of a path at the position where the path has a value.

    A candidate binds a shared axis as a whole, so a member of a discrete shared axis moves every member to the first
    position at which the member has the value, and a member of a continuous shared axis moves the axis to the middle
    of the fractions at which the member has it. The values of the result are member paths.

    Args:
        study: The study.
        candidate: The candidate.
        path: A member path of a proposer axis of the candidate's structure.
        value: The value of the path.

    Returns:
        The moved candidate.

    Raises:
        ValueError: If the path is no member of a proposer axis, or a discrete shared axis has no position with the
            value.
    """
    axis = _proposer_axis(study=study, structure=candidate.structure, path=path)
    values = study.space[candidate.structure].member_values(candidate.values)
    if axis.key == path:
        values[path] = value
    elif not axis.continuous:
        index = next((index for index in range(axis.count) if axis.at_index(index)[path] == value), None)
        if index is None:
            raise ValueError(f"The axis {axis.key!r} has no position at which {path} is {value!r}.")
        values.update(axis.at_index(index))
    else:
        low, high = axis.members[path].fraction_bounds(value)
        values.update(axis.at(min(max((low + high) / 2, 0.0), 1.0)))
    return Candidate(structure=candidate.structure, values=values)


def preferred_candidate(*, study: Study, view: ArchiveView, candidate: Candidate) -> Candidate:
    """The candidate with each advised path at the value its advice prefers.

    The advice is asked once, at the given candidate, and the first piece of advice of each searched path moves its
    axis (`moved`). An axis is moved once, by its first advised path, so two advised members of one shared axis do not
    undo each other. A result that does not bind gives the candidate unchanged, and so does a view without findings.

    Args:
        study: The study.
        view: The view, whose `findings` and `facts` are read.
        candidate: The candidate.

    Returns:
        The preferred candidate.
    """
    if not view.findings:
        return candidate
    result = candidate
    moved_axes: set[str] = set()
    for item in advice(study=study, view=view, candidate=candidate):
        if not item.searched:
            continue
        axis = _proposer_axis(study=study, structure=candidate.structure, path=item.path)
        if axis.key in moved_axes:
            continue
        moved_axes.add(axis.key)
        try:
            result = moved(study=study, candidate=result, path=item.path, value=item.prefer)
        except ValueError:
            return candidate
    try:
        study.bind(candidate=result)
    except RecipeError:
        return candidate
    return result


def unresolved(*, study: Study, view: ArchiveView, candidate: Candidate) -> list[str]:
    """The findings that would speak at a candidate and lack a fact, each as finding, entry, and source name.

    Args:
        study: The study.
        view: The view, whose `findings` and `facts` are read.
        candidate: The candidate.

    Returns:
        One string per finding and entry, e.g., `"lora-capacity/1 on lora: data"`.

    Raises:
        RecipeError: If the candidate does not bind.
    """
    if not view.findings:
        return []
    template, assignment, _ = _binding(study=study, candidate=candidate)
    missing: list[str] = []
    for asked in _walk(structure=candidate.structure, template=template, assignment=assignment,
                       findings=view.findings):
        names = [name for name, source in asked.sources.items() if source_digest(source) not in view.facts]
        if names:
            missing.append(f"{finding_id(asked.finding)} on {asked.name}: {', '.join(names)}")
    return missing


__all__ = [
    "FACT_COMBINATIONS",
    "advice",
    "advise_template",
    "fact_sources",
    "moved",
    "place",
    "preferred_candidate",
    "resolve_facts",
    "sources_at",
    "unresolved",
]
