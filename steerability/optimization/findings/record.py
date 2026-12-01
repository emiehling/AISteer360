"""The record of what a run was told by its findings, and a report that sets it next to what the search found.

`StudySession.start` records the advice at the default candidate of each structure in the `advice` table of the
`"optimization/2"` schema (`record_advice`). A row is keyed by study, finding, structure, path, and the facts the
statement was computed from, so a fact that is measured again (e.g., after an upgrade of TRL) writes a new row, and
`load_advice` reads the latest row of each finding, structure, and path. `finding_report` reads the archive for each
recorded path and does no model work.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from steerability.algorithms.core.identity import canonical_json, content_id
from steerability.algorithms.core.recipe import Choice, RecipeError
from steerability.algorithms.core.store import StoreIntegrityError
from steerability.optimization.findings.contract import Advice
from steerability.optimization.study import dumps, ensure_tables, now

if TYPE_CHECKING:
    from steerability.algorithms.core.store import Store
    from steerability.optimization.study import Study

RELATIVE_TOLERANCE = 1e-9  # the relative difference at which two recorded numbers count as equal


def _same(left: Any, right: Any) -> bool:
    """Whether two parsed JSON values are equal, with numbers equal within `RELATIVE_TOLERANCE`."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right and type(left) is type(right)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=RELATIVE_TOLERANCE)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def record_advice(*, store: Store, study: Study, advice: Sequence[Advice]) -> None:
    """Record what a run was told: one row per study, finding, structure, path, and facts.

    A row is written once. Recording the same key again with the same content (numbers equal within a relative
    difference of 1e-9) does nothing.

    Args:
        store: The store.
        study: The study.
        advice: The advice.

    Raises:
        StoreIntegrityError: If a key is recorded with other content, i.e., a finding gives another statement for the
            same arguments and facts without changing its version.
    """
    ensure_tables(store)
    for item in advice:
        content = dumps(item.to_json())
        key = (study.id, item.finding, item.structure, item.path, content_id(list(item.facts)))
        store.execute(
            """INSERT OR IGNORE INTO advice (study_id, finding, structure, path, facts, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (*key, content, now()),
        )
        stored = store.execute(
            """SELECT content FROM advice WHERE study_id = ? AND finding = ? AND structure = ? AND path = ?
                AND facts = ?""",
            key,
        ).fetchone()
        if not _same(json.loads(stored[0]), json.loads(content)):
            raise StoreIntegrityError(
                f"The finding {item.finding} gives a statement about {item.path} of structure {item.structure!r} that "
                "differs from the recorded one for the same arguments and facts; a finding whose statement changes "
                "must change its version."
            )


def load_advice(*, store: Store, study: Study) -> list[Advice]:
    """The recorded advice of a study: the latest row of each finding, structure, and path.

    Args:
        store: The store.
        study: The study.

    Returns:
        The advice, in the order of `study.space`, then by finding and path.
    """
    ensure_tables(store)
    rows = store.execute(
        "SELECT finding, structure, path, content FROM advice WHERE study_id = ? ORDER BY rowid", (study.id,),
    ).fetchall()
    latest: dict[tuple[str, str, str], str] = {}
    for finding, structure, path, content in rows:
        latest[(finding, structure, path)] = content
    order = {structure: index for index, structure in enumerate(study.space)}
    keys = sorted(latest, key=lambda key: (order.get(key[1], len(order)), key[0], key[2]))
    return [Advice.from_json(json.loads(latest[key])) for key in keys]


def _text(value: Any) -> str:
    if isinstance(value, float):
        return format(value, ".3g")
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else json.dumps(value)


@dataclass(frozen=True, kw_only=True)
class FindingReport:
    """A recorded piece of advice next to what the archive holds for its path.

    Attributes:
        advice: The advice.
        tried: One mapping per value of the path that a recorded candidate of the structure took, with `"value"`,
            `"candidates"`, `"accepted"`, and `"best_fitness"` (None without an accepted candidate). Values of a
            `Choice` come in the order of the range, and other values ascending. Empty for a path the study does
            not search.
        best: The value of the accepted candidate with the highest fitness, or None.
        verdict: `"inside"` when `best` lies in the statement's range (for a verdict, when it is one of the values
            that fit), `"outside"` when it does not, and `"untested"` when fewer than two values were tried, nothing
            is accepted, or the study does not search the path.
    """

    advice: Advice
    tried: tuple[Mapping[str, Any], ...]
    best: Any | None
    verdict: str

    def line(self) -> str:
        """The advice's own line, the counts per value, and one closing sentence for the verdict."""
        parts = [f"{self.advice.structure} {self.advice.line()}"]
        if self.tried:
            counts = []
            for item in self.tried:
                best = "" if item["best_fitness"] is None else f", best fitness {_text(item['best_fitness'])}"
                noun = "candidate" if item["candidates"] == 1 else "candidates"
                accepted = f"{item['accepted']} accepted{best}"
                counts.append(f"{_text(item['value'])} ({item['candidates']} {noun}, {accepted})")
            parts.append(f"Tried: {'; '.join(counts)}.")
        if not self.advice.searched:
            parts.append("The study does not search this setting.")
        elif self.verdict == "untested":
            parts.append("The archive does not test the advice, since fewer than two values were tried or none was "
                         "accepted.")
        else:
            where = "lies in" if self.verdict == "inside" else "lies outside"
            parts.append(f"The best accepted value, {_text(self.best)}, {where} what the finding advises.")
        return " ".join(parts)


def _report(*, study: Study, item: Advice, view: Any) -> FindingReport:
    if not item.searched or item.structure not in study.space:
        return FindingReport(advice=item, tried=(), best=None, verdict="untested")
    template = study.space[item.structure]
    groups: dict[str, dict[str, Any]] = {}
    best: tuple[float, str, Any] | None = None
    for entry in view:
        if entry.structure != item.structure:
            continue
        try:
            values = template.member_values(entry.values)
        except RecipeError:
            continue
        if item.path not in values:
            continue
        value = values[item.path]
        group = groups.setdefault(canonical_json(value), {
            "value": value, "candidates": 0, "accepted": 0, "best_fitness": None,
        })
        group["candidates"] += 1
        if entry.status == "accepted":
            group["accepted"] += 1
            if group["best_fitness"] is None or entry.fitness > group["best_fitness"]:
                group["best_fitness"] = entry.fitness
            if best is None or entry.fitness > best[0] or (entry.fitness == best[0] and entry.candidate_id < best[1]):
                best = (entry.fitness, entry.candidate_id, value)
    member = next((axis.members[item.path] for axis in template.axes().values() if item.path in axis.members), None)
    if isinstance(member, Choice):
        positions = {canonical_json(value): index for index, value in reversed(list(enumerate(member.values)))}
        tried = sorted(groups.items(), key=lambda pair: positions.get(pair[0], len(positions)))
    else:
        tried = sorted(groups.items(), key=lambda pair: pair[1]["value"])
    best_value = None if best is None else best[2]
    if len(tried) < 2 or best is None:
        verdict = "untested"
    elif item.statement.verdict:
        inside = any(canonical_json(value) == canonical_json(best_value) for value in item.values)
        verdict = "inside" if inside else "outside"
    else:
        verdict = "inside" if item.statement.low <= best_value <= item.statement.high else "outside"
    return FindingReport(advice=item, tried=tuple(group for _, group in tried), best=best_value, verdict=verdict)


def finding_report(*, study: Study, store: Store) -> list[FindingReport]:
    """Each recorded piece of advice next to what the archive holds for its path. No model work.

    Args:
        study: The study.
        store: The store of its runs.

    Returns:
        One report per piece of `load_advice`, in its order.
    """
    from steerability.optimization.evaluation.archive import Archive

    view = Archive(study, store).view()
    return [_report(study=study, item=item, view=view) for item in load_advice(store=store, study=study)]


__all__ = ["FindingReport", "finding_report", "load_advice", "record_advice"]
