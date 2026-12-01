"""A proposer that trains and evaluates the values that a run's findings advise."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from steerability.optimization.findings.channel import advice, moved, preferred_candidate
from steerability.optimization.search.population import initial_population, is_trained, trained_values
from steerability.optimization.search.proposers.base import BaseProposer

if TYPE_CHECKING:
    from steerability.optimization.evaluation.archive import ArchiveView
    from steerability.optimization.study import Candidate, Study


class AdvisedProposer(BaseProposer):
    """The values that the findings on the view advise, structure by structure in the order of `study.space`.

    For each structure, the proposer begins from its start candidate (the first member of `initial_population`) and
    takes the first piece of advice of each searched path there. It proposes the start candidate with every advised
    path at its preferred value (`preferred_candidate`), and then, for each advised path and each other value inside
    the advice's range (`Advice.values`), that candidate with the path moved to the value (`moved`). A structure
    without an advised path gets no candidate. When no new structural fit may run (`ArchiveView.fits_open` is false),
    only candidates whose training entries take trained values are proposed. Candidates that do not bind, that are in
    the archive, or that the proposer proposed before are left out, so the proposer ends when nothing advised is new.

    Args:
        study: The study.
        structures: The structures to propose, or None for every structure of the study.

    Raises:
        ValueError: If `structures` is empty or gives a structure that is not in the study's space.
    """

    name = "advised"

    def __init__(self, study: Study, *, structures: Sequence[str] | None = None) -> None:
        super().__init__(study=study, structures=structures)

    def ask(self, view: ArchiveView, n: int) -> list[Candidate]:
        """The next `n` advised candidates that are new, on trained values when no new fit may run."""
        candidates: list[Candidate] = []
        for structure in self.structures:
            start = initial_population(study=self.study, view=view, structures=[structure])[structure][0]
            items = {}
            for item in advice(study=self.study, view=view, candidate=start):
                if item.searched and item.path not in items:
                    items[item.path] = item
            if not items:
                continue
            base = preferred_candidate(study=self.study, view=view, candidate=start)
            found = [base]
            for item in items.values():
                for value in item.values:
                    if value != item.prefer:
                        found.append(moved(study=self.study, candidate=base, path=item.path, value=value))
            if not view.fits_open:
                trained = trained_values(study=self.study, view=view, structure=structure)
                found = [candidate for candidate in found
                         if is_trained(study=self.study, candidate=candidate, trained=trained)]
            candidates.extend(found)
        return self._take_new(candidates=candidates, view=view, n=n)


__all__ = ["AdvisedProposer"]
