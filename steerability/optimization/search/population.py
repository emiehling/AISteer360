"""What a search engine begins from and what it may propose, read from the archive's view.

An engine that begins from known candidates (the programs of OpenEvolve's islands, the first episode of an
`AgentProposer`) takes them from the archive (`initial_population`). Whatever an earlier phase of a run found is
therefore where a later engine begins, and handing one engine's results to another needs no interface of its own. When
no new training may run (`ArchiveView.fits_open` is false), an engine proposes only the values of a training that have
been trained (`trained_values`, `is_trained`). A structure whose candidates are all recorded has nothing left to
evaluate (`candidate_count`, `open_structures`). A structure without results begins at the values its findings
advise (`preferred_candidate`).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from steerability.algorithms.core.identity import canonical_json
from steerability.algorithms.core.recipe import RecipeError
from steerability.optimization.findings.channel import preferred_candidate
from steerability.optimization.search.engine import select_structures
from steerability.optimization.study import Candidate

if TYPE_CHECKING:
    from steerability.algorithms.core.recipe import Axis
    from steerability.optimization.evaluation.archive import ArchiveEntry, ArchiveView
    from steerability.optimization.study import Study


def initial_population(
    *,
    study: Study,
    view: ArchiveView,
    initial_candidates: Sequence[Candidate] = (),
    per_structure: int = 1,
    structures: Sequence[str] | None = None,
) -> dict[str, list[Candidate]]:
    """For each structure, the candidates an engine begins from, best first; never empty.

    For each structure, in the order of `study.space` (restricted to `structures` when given), candidates are taken
    until there are `per_structure`, from these sources in order:

    1. The accepted entries of the structure in the view, by fitness, highest first (ties by candidate id).
    2. The `initial_candidates` of the structure, in the order given, also when the archive rejected them.
    3. One candidate composed from other structures (e.g., a `prompt+caa` structure begins from the best prompt of
       `prompt` and the best layer of `caa`). Each proposer axis of the structure takes its value from the accepted
       entry with the highest fitness, of any structure, whose values contain the axis (by its key, or by all of its
       member paths). The composed candidate is used only when every axis found a value and it binds.
    4. The structure's default candidate (`Study.default_candidate`) with each advised path at the value its advice
       prefers (`preferred_candidate`), which is the default candidate itself when the view has no findings.

    Sources 3 and 4 are fallbacks, i.e., they are used only for a structure that has no candidate from sources 1 and
    2, and they contribute one candidate. Candidates are built from an entry's structure and values, an entry whose
    values do not bind is skipped, and candidates with the same `study.candidate_id` are taken once.

    Args:
        study: The study.
        view: The archive's view.
        initial_candidates: The candidates given to `run_study`.
        per_structure: The largest number of candidates per structure.
        structures: The structures, or None for every structure of the study.

    Returns:
        Mapping from structure name to its candidates, best first, in the order of `study.space`.

    Raises:
        ValueError: If `per_structure` is not a positive integer, or `structures` gives a structure that is not in
            the study's space.
    """
    if isinstance(per_structure, bool) or not isinstance(per_structure, int) or per_structure < 1:
        raise ValueError(f"per_structure must be a positive integer; got {per_structure!r}.")
    accepted = view.accepted()
    population: dict[str, list[Candidate]] = {}
    for structure in select_structures(study=study, structures=structures):
        taken: list[Candidate] = []
        seen: set[str] = set()

        def take(*, candidate: Candidate) -> None:
            try:
                candidate_id = study.candidate_id(candidate=candidate)
            except RecipeError:
                return
            if candidate_id not in seen:
                seen.add(candidate_id)
                taken.append(candidate)

        sources = [
            *(Candidate(structure=entry.structure, values=entry.values)
              for entry in accepted if entry.structure == structure),
            *(candidate for candidate in initial_candidates if candidate.structure == structure),
        ]
        for candidate in sources:
            if len(taken) >= per_structure:
                break
            take(candidate=candidate)
        if not taken:
            composed = _composed(study=study, structure=structure, accepted=accepted)
            if composed is not None:
                take(candidate=composed)
        if not taken:
            default = study.default_candidate(structure=structure)
            taken.append(preferred_candidate(study=study, view=view, candidate=default))
        population[structure] = taken
    return population


def trained_values(*, study: Study, view: ArchiveView, structure: str) -> dict[str, list[dict[str, Any]]]:
    """For each training entry of a structure, the values of its proposer axes under which it has been trained.

    A training entry is an entry that trains or merges (`Study.training_entries`), and its axes are the structure's
    proposer axes with a member in the entry. A combination of their values is listed when an entry of the view, of any
    structure whose entry of that name is the same (the same method and arguments), was decided after stage 1, where the
    fits run. The helper reads the view only.

    Args:
        study: The study.
        view: The archive's view.
        structure: A key of `study.space`.

    Returns:
        Mapping from training entry name to its combinations, in entry order. Each combination maps every member
        path of the entry's axes to a value, and the combinations follow the recording order without repeats. An
        entry without proposer axes has the one empty combination once it has been trained.

    Raises:
        RecipeError: If the structure is unknown.
    """
    training = study.training_entries(structure=structure)
    axes = _training_axes(study=study, structure=structure)
    found: dict[str, list[dict[str, Any]]] = {name: [] for name in training}
    seen: dict[str, set[str]] = {name: set() for name in training}
    for entry in view:
        if entry.stage < 2 or entry.structure not in study.space:
            continue
        other = study.training_entries(structure=entry.structure)
        for name, identity in training.items():
            if other.get(name) != identity:
                continue
            combination: dict[str, Any] = {}
            for axis in axes[name]:
                values = _member_values(axis=axis, values=entry.values)
                if values is None:
                    break
                combination.update(values)
            else:
                key = canonical_json(value=combination)
                if key not in seen[name]:
                    seen[name].add(key)
                    found[name].append(combination)
    return found


def is_trained(*, study: Study, candidate: Candidate, trained: Mapping[str, Sequence[Mapping[str, Any]]]) -> bool:
    """Whether every training entry of a candidate's structure takes a combination listed in `trained`.

    Args:
        study: The study.
        candidate: The candidate.
        trained: The `trained_values` of the candidate's structure.

    Returns:
        True when the candidate's values of each training entry's axes equal one of the entry's combinations.

    Raises:
        RecipeError: If the candidate's structure is unknown.
    """
    for name, axes in _training_axes(study=study, structure=candidate.structure).items():
        combination: dict[str, Any] = {}
        for axis in axes:
            values = _member_values(axis=axis, values=candidate.values)
            if values is None:
                return False
            combination.update(values)
        key = canonical_json(value=combination)
        if all(canonical_json(value=listed) != key for listed in trained.get(name, ())):
            return False
    return True


def candidate_count(
    *,
    study: Study,
    structure: str,
    trained: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> int | None:
    """The number of candidates of a structure, or None when it has no bound.

    Without `trained`, the count is the product of the position counts of the structure's proposer axes, i.e., 1 for
    a structure without proposer axes and None when an axis is continuous or a `Text` range. With `trained` (the
    structure's `trained_values`), the axes of each training entry take only the entry's listed combinations. The
    count is then 0 when a training entry has no combination, else None when another axis has no bound, else the
    product of the position counts of the other axes and of the number of combinations of each training entry.

    The count is never below the number of distinct candidates, and it can be above it, e.g., when a `Choice` repeats a
    value, when an integer `Interval` is an axis (it counts as having no bound), when one axis is shared by two
    training entries, when a listed combination still needs a training under other structural entries, or when a
    candidate needs more new trainings than the limits leave.

    Args:
        study: The study.
        structure: A key of `study.space`.
        trained: The `trained_values` of the structure, or None to count every combination of its axes.

    Returns:
        The count, or None.

    Raises:
        RecipeError: If the structure is unknown.
    """
    axes = study.proposer_axes(structure=structure)
    if trained is None:
        counts = [axis.count for axis in axes.values()]
        return None if any(count is None for count in counts) else math.prod(counts)
    training_axes = _training_axes(study=study, structure=structure)
    combinations = [len(trained.get(name, ())) for name in training_axes]
    if any(count == 0 for count in combinations):
        return 0
    covered = {axis.key for entry_axes in training_axes.values() for axis in entry_axes}
    others = [axis.count for key, axis in axes.items() if key not in covered]
    if any(count is None for count in others):
        return None
    return math.prod(others) * math.prod(combinations)


def open_structures(
    *,
    study: Study,
    view: ArchiveView,
    structures: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """The structures that still have a candidate the session would evaluate, in the order of `study.space`.

    A structure is open when its `candidate_count` is None or above the number of its entries in the view. When no
    new structural fit may run (`view.fits_open` is false), the count is taken over the structure's trained values
    (`trained_values`), and only the entries whose candidate takes trained values (`is_trained`) are counted. Since the
    count is never too small, a structure that still has a candidate is never closed. The function reads the view and
    the study only.

    Args:
        study: The study.
        view: The archive's view.
        structures: The structures, or None for every structure of the study.

    Returns:
        The open structures.

    Raises:
        ValueError: If `structures` gives a structure that is not in the study's space.
    """
    found: list[str] = []
    for structure in select_structures(study=study, structures=structures):
        trained = None if view.fits_open else trained_values(study=study, view=view, structure=structure)
        total = candidate_count(study=study, structure=structure, trained=trained)
        if total is None:
            found.append(structure)
            continue
        recorded = [Candidate(structure=structure, values=item.values) for item in view if item.structure == structure]
        if trained is not None:
            recorded = [item for item in recorded if is_trained(study=study, candidate=item, trained=trained)]
        if len(recorded) < total:
            found.append(structure)
    return tuple(found)


def _training_axes(*, study: Study, structure: str) -> dict[str, list[Axis]]:
    """The proposer axes of a structure with a member in each training entry, by entry name."""
    proposer = study.proposer_axes(structure=structure).values()
    return {
        name: [axis for axis in proposer if any(path.partition(".")[0] == name for path in axis.members)]
        for name in study.training_entries(structure=structure)
    }


def _member_values(*, axis: Axis, values: Mapping[str, Any]) -> dict[str, Any] | None:
    """The value of every member path of an axis in a candidate's values, or None when the values do not give it."""
    if all(path in values for path in axis.members):
        return {path: values[path] for path in axis.members}
    if axis.key not in values:
        return None
    try:
        return axis.at(fraction=values[axis.key]) if axis.continuous else axis.at_index(index=values[axis.key])
    except (RecipeError, TypeError):
        return None


def _composed(*, study: Study, structure: str, accepted: Sequence[ArchiveEntry]) -> Candidate | None:
    """The candidate of a structure whose proposer axes take their values from the best accepted entries, or None."""
    values: dict[str, Any] = {}
    for axis in study.proposer_axes(structure=structure).values():
        bound = (_axis_values(axis=axis, values=entry.values) for entry in accepted)
        found = next((item for item in bound if item is not None), None)
        if found is None:
            return None
        values.update(found)
    return Candidate(structure=structure, values=values)


def _axis_values(*, axis: Axis, values: Mapping[str, Any]) -> dict[str, Any] | None:
    """The values of an axis in a candidate's values: by the axis key, or by all of its member paths, or None."""
    if axis.key in values:
        return {axis.key: values[axis.key]}
    if all(path in values for path in axis.members):
        return {path: values[path] for path in axis.members}
    return None


__all__ = ["candidate_count", "initial_population", "is_trained", "open_structures", "trained_values"]
