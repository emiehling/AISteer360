"""The contract of a finding, i.e., a published result about the values of a control's arguments.

A `Finding` reads a template entry's arguments and the facts it asks for (fit sources resolved on the base model and
the fit data), and it says where to look on the axes of the entry (`Statement`). It reads no benchmark item, no
evidence, and no archive. A piece of advice (`Advice`) is a statement placed on the values that a path of a
template offers, together with what the finding is and where it was published, so that it can be read on its own.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from steerability.algorithms.core.identity import content_id

FINDING_ID_DIGEST = 8  # the characters of the content id of a finding's arguments in its id


class Finding(Protocol):
    """A published result about the values of the arguments of some controls.

    A finding that takes arguments of its own is a dataclass, so that its arguments enter its id (`finding_id`).

    Attributes:
        name: The finding's name, e.g., `"lora-capacity"`.
        version: The finding's version. A finding whose statement changes for the same arguments and facts changes
            its version.
        reference: Where the result is published, e.g., a URL.
        limits: The conditions under which the result was derived and what it does not say.
        methods: The method keys of the controls the finding speaks about, e.g., `("structural_control/sft",)`.
    """

    name: str
    version: str
    reference: str
    limits: str
    methods: tuple[str, ...]

    def needs(self, *, method: str, arguments: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The fit sources the finding needs about an entry, by name.

        Args:
            method: The entry's method key.
            arguments: The entry's arguments, with their defaults filled in.

        Returns:
            The fit sources by name, an empty mapping when the finding needs none, or None when the finding says
            nothing about the entry.
        """

    def advise(self, *, arguments: Mapping[str, Any], facts: Mapping[str, Any]) -> Sequence[Statement]:
        """What the finding says about an entry.

        Args:
            arguments: The entry's arguments, with their defaults filled in.
            facts: The value of each source of `needs`, by name.

        Returns:
            The statements, possibly none.
        """


@dataclass(frozen=True, kw_only=True)
class Statement:
    """What a finding says about one argument of an entry.

    A statement has one of two forms. A statement about a number gives a value and a range around it (`value`,
    `low`, `high`) and whether the argument is compared by ratio (`log`). A statement about an argument that is not
    a number is a verdict on the value the argument has (`fits`). A statement with both forms or with neither is
    refused when the finding's advice is read.

    Attributes:
        argument: The argument's name, with a dotted name for a value inside a nested mapping.
        value: The value the finding points to.
        low: The lower end of the range.
        high: The upper end of the range.
        log: Whether values are compared by ratio.
        fits: Whether the argument's value fits, for a verdict.
        numbers: The numbers the statement was computed from, by name.
        because: The sentence that explains the statement, a format string over `numbers`.
    """

    argument: str
    value: float | None = None
    low: float | None = None
    high: float | None = None
    log: bool = False
    fits: bool | None = None
    numbers: Mapping[str, float] = field(default_factory=dict)
    because: str = ""

    @property
    def verdict(self) -> bool:
        """Whether the statement is a verdict (`fits`) rather than a statement about a number."""
        return self.fits is not None


def _text(value: Any) -> str:
    """A value as text: a number in three significant digits, any other value as JSON."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return json.dumps(value, sort_keys=True)
    if isinstance(value, int):
        return str(value)
    return format(value, ".3g")


def _plain(value: Any) -> Any:
    """A value with its tuples as lists and its mappings as dicts, as JSON gives it back."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _listed(values: Sequence[Any]) -> str:
    texts = [_text(value) for value in values]
    return texts[0] if len(texts) == 1 else f"{', '.join(texts[:-1])} and {texts[-1]}"


@dataclass(frozen=True, kw_only=True)
class Advice:
    """A finding's statement about one path of a structure, placed on the values that the path offers.

    Attributes:
        finding: The finding's id (`finding_id`).
        structure: The structure.
        path: The path `"<entry name>.<argument>"`.
        searched: Whether the path is a member of a proposer axis of the study's structure, or None without a study.
        bound: The value the path has at the binding the finding was asked at.
        at: The entry's other ranges with their values at that binding, by path.
        prefer: The offered value the advice prefers.
        values: For a number, the offered values inside the statement's range, nearest first. For a verdict, the
            offered values that fit, in the order of the range.
        offered: `"inside"` when `values` is not empty, else the side on which the offered values lie (`"above"` or
            `"below"`), or `"outside"` for a verdict that no value fits.
        statement: The statement.
        sentence: The statement's sentence, filled from its numbers.
        reference: The finding's reference.
        limits: The finding's limits.
        facts: The digests of the fit sources the statement was computed from, sorted.
    """

    finding: str
    structure: str
    path: str
    searched: bool | None
    bound: Any
    at: Mapping[str, Any]
    prefer: Any
    values: tuple[Any, ...]
    offered: str
    statement: Statement
    sentence: str
    reference: str
    limits: str
    facts: tuple[str, ...] = ()

    def where(self) -> str:
        """Where the bound value lies relative to the statement.

        For a statement about a number, the result is `"inside"`, `"above"`, or `"below"` its range. For a verdict, it
        is `"inside"` when the bound value fits and `"outside"` when it does not.
        """
        statement = self.statement
        if statement.verdict:
            return "inside" if statement.fits else "outside"
        if self.bound > statement.high:
            return "above"
        return "below" if self.bound < statement.low else "inside"

    def to_json(self) -> dict[str, Any]:
        """Every field of the record as JSON values, with the statement as a nested mapping."""
        return {
            "finding": self.finding,
            "structure": self.structure,
            "path": self.path,
            "searched": self.searched,
            "bound": _plain(self.bound),
            "at": _plain(dict(self.at)),
            "prefer": _plain(self.prefer),
            "values": _plain(list(self.values)),
            "offered": self.offered,
            "statement": _plain(dataclasses.asdict(self.statement)),
            "sentence": self.sentence,
            "reference": self.reference,
            "limits": self.limits,
            "facts": list(self.facts),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Advice:
        """The record of `to_json`, with `values` and `facts` as tuples."""
        statement = dict(data["statement"])
        statement["numbers"] = dict(statement.get("numbers") or {})
        return cls(
            finding=data["finding"],
            structure=data["structure"],
            path=data["path"],
            searched=data["searched"],
            bound=data["bound"],
            at=dict(data["at"]),
            prefer=data["prefer"],
            values=tuple(data["values"]),
            offered=data["offered"],
            statement=Statement(**statement),
            sentence=data["sentence"],
            reference=data["reference"],
            limits=data["limits"],
            facts=tuple(data["facts"]),
        )

    def line(self) -> str:
        """The advice as one paragraph of text, which depends on this record alone.

        The paragraph gives the path, the finding, the value and its range (or the verdict), where the path's
        values lie, the values of the entry's other ranges it was asked at, the sentence, the limits, and the
        reference.
        """
        statement = self.statement
        parts: list[str] = []
        if statement.verdict:
            parts.append(f"`{self.path}`: `{self.finding}` says that {_text(self.bound)} "
                         f"{'fits' if statement.fits else 'does not fit'}.")
            if self.values:
                verb = "fits" if len(self.values) == 1 else "fit"
                parts.append(f"Of this setting's values, {_listed(self.values)} {verb}, and {_text(self.prefer)} is "
                             "preferred.")
            else:
                parts.append("No value of this setting fits.")
        else:
            parts.append(f"`{self.path}`: `{self.finding}` points to {_text(statement.value)} (range "
                         f"{_text(statement.low)} to {_text(statement.high)}).")
            if self.values:
                verb = "is" if len(self.values) == 1 else "are"
                nearest = "" if len(self.values) == 1 else f", and {_text(self.prefer)} is nearest"
                parts.append(f"Of this setting's values, {_listed(self.values)} {verb} in the range{nearest}.")
            else:
                parts.append(f"No value of this setting is in the range. Its values lie {self.offered} it, and "
                             f"{_text(self.prefer)} is nearest.")
        if self.at:
            bound = ", ".join(f"`{path}` = {_text(value)}" for path, value in self.at.items())
            parts.append(f"Asked at {bound}.")
        if self.sentence:
            parts.append(self.sentence)
        parts.append(f"Limits: {self.limits}")
        parts.append(f"Reference: {self.reference}")
        return " ".join(parts)


def finding_id(finding: Finding) -> str:
    """The id of a finding: `"<name>/<version>"`, with a digest of its arguments when one differs from its default.

    The digest is `"#"` followed by the first eight characters of the content id of the finding's dataclass fields.
    It is added only when a field differs from its default, so `LoRACapacity()` is `lora-capacity/1`.

    Args:
        finding: The finding.

    Returns:
        The id.
    """
    base = f"{finding.name}/{finding.version}"
    if not dataclasses.is_dataclass(finding):
        return base
    values: dict[str, Any] = {}
    differs = False
    for item in dataclasses.fields(finding):
        if not item.init:
            continue
        value = getattr(finding, item.name)
        values[item.name] = value
        if item.default is not dataclasses.MISSING:
            default = item.default
        elif item.default_factory is not dataclasses.MISSING:
            default = item.default_factory()
        else:
            differs = True
            continue
        differs = differs or value != default
    return f"{base}#{content_id(values)[:FINDING_ID_DIGEST]}" if differs else base


__all__ = ["Advice", "Finding", "Statement", "finding_id"]
