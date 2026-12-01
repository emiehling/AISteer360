"""The OpenEvolve controller process of `OpenEvolveEngine`.

Run as `python -m steerability.optimization.search._openevolve_controller <run_dir>` with the evaluation service's
address in `STEERABILITY_EVAL_ADDRESS` and its authkey, in hex, in `STEERABILITY_EVAL_KEY`. The controller runs
`openevolve.api.run_evolution` on the files in `run_dir`, with a population strategy that asks the service for the
archive's estimates:

- `admit` keeps a program without a parent (an initial program, which OpenEvolve requires to be admitted) and
  otherwise keeps a program only when the archive accepted it with a positive fitness, it belongs to its island's
  structure (`islands.json`), and its candidate is new on the island (`admit_program`).
- `replace_cell` replaces an incumbent that the archive has not accepted, or one whose fitness is lower than the
  candidate's.
- `archive` keeps each island's best accepted programs as OpenEvolve's elites, at most a share of the elite list per
  island, and replaces an elite that the archive no longer accepts first (`archive_decision`).
- `migration_due` follows OpenEvolve's interval in island generations, and only when a structure has two or more
  islands (`migration_due`). `migrate` sends each island's best accepted program that is not a migrant copy to the
  next island of its structure, so programs migrate only between islands of one structure (`migration_moves`).

An island selector places each iteration on an island whose structure still has a candidate to evaluate, as the
service's `open` operation reports (`choose_island`).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from steerability.optimization.evaluation.service import call

logger = logging.getLogger(__name__)

ADDRESS_ENV = "STEERABILITY_EVAL_ADDRESS"
KEY_ENV = "STEERABILITY_EVAL_KEY"

Estimate = Callable[[str], Mapping[str, Any]]

_UNKNOWN = {"known": False, "accepted": False, "fitness": 0.0, "candidate_id": None, "structure": None}


def _safe(estimate: Estimate, code: str) -> Mapping[str, Any]:
    try:
        return estimate(code)
    except Exception:
        logger.warning("The evaluation service did not answer an estimate.", exc_info=True)
        return dict(_UNKNOWN)


@dataclass
class Admitted:
    """The candidates admitted to each island, and the OpenEvolve programs whose candidates are counted.

    Attributes:
        candidates: Mapping from island index to the ids of the candidates admitted to it.
        programs: The ids of the OpenEvolve programs whose candidates are in `candidates`.
    """

    candidates: dict[int, set[str]] = field(default_factory=dict)
    programs: set[str] = field(default_factory=set)


def admit_program(
    *,
    snapshot: Any,
    candidate: Any,
    island: int,
    structures: Sequence[str],
    admitted: Admitted,
    estimate: Estimate,
) -> bool:
    """Whether to admit a program to an island.

    A program without a parent is admitted, since OpenEvolve requires it for the first program. Any other program is
    admitted when all of these are true, checked in this order:

    1. Its metrics have `combined_score`. When OpenEvolve's stage-2 timeout fires while the service is still
       evaluating, OpenEvolve keeps the stage-1 metrics only, and the fitness it would store is wrong. The result is
       recorded in the archive, and a later proposal of the candidate is a lookup with the correct score.
    2. The archive accepted its candidate with a positive fitness.
    3. Its candidate's structure is the island's.
    4. Its candidate is new on the island. OpenEvolve rejects a rewrite only when it is identical to its parent,
       and without this rule a known candidate (which costs no model work) would be admitted again.

    The candidate of every admitted program is recorded in `admitted`. The island's programs that `admitted` does
    not count yet (after a resume from a checkpoint) are counted first, with one estimate each.

    Args:
        snapshot: OpenEvolve's `PopulationSnapshot` (`islands` and `programs` are read).
        candidate: The program's `ProgramState` (`id`, `parent_id`, `code`, and `metrics` are read).
        island: The index of the island the program is added to.
        structures: The structure of each island, by island index.
        admitted: The record of admitted candidates, which the call updates.
        estimate: A function returning the archive's estimate of a program text.

    Returns:
        The decision.
    """
    known = admitted.candidates.setdefault(island, set())
    members = snapshot.islands[island] if island < len(snapshot.islands) else ()
    for program_id in members:
        if program_id in admitted.programs:
            continue
        admitted.programs.add(program_id)
        program = snapshot.programs.get(program_id)
        candidate_id = None if program is None else _safe(estimate=estimate, code=program.code).get("candidate_id")
        if candidate_id is not None:
            known.add(candidate_id)
    if candidate.parent_id is None:
        candidate_id = _safe(estimate=estimate, code=candidate.code).get("candidate_id")
        if candidate_id is not None:
            known.add(candidate_id)
        admitted.programs.add(candidate.id)
        return True
    if "combined_score" not in candidate.metrics:
        return False
    reply = _safe(estimate=estimate, code=candidate.code)
    if not reply.get("accepted") or float(reply.get("fitness", 0.0)) <= 0.0:
        return False
    if island >= len(structures) or reply.get("structure") != structures[island]:
        return False
    candidate_id = reply.get("candidate_id")
    if candidate_id is None or candidate_id in known:
        return False
    known.add(candidate_id)
    admitted.programs.add(candidate.id)
    return True


def _standing(estimate: Estimate, code: str) -> tuple[bool, float]:
    """Whether the archive accepts a program's candidate, and its fitness, from the archive's latest result."""
    reply = _safe(estimate, code)
    return bool(reply.get("accepted")), float(reply.get("fitness", 0.0))


def replace_program(candidate: Any, incumbent: Any, estimate: Estimate) -> bool:
    """Whether a program replaces a cell's incumbent: when the incumbent is not accepted or has a lower fitness.

    Args:
        candidate: The new program's `ProgramState`.
        incumbent: The cell's current `ProgramState`.
        estimate: A function returning the archive's estimate of a program text.

    Returns:
        The decision.
    """
    incumbent_accepted, incumbent_fitness = _standing(estimate, incumbent.code)
    if not incumbent_accepted:
        return True
    return _standing(estimate, candidate.code)[1] > incumbent_fitness


def archive_decision(*, snapshot: Any, candidate: Any, estimate: Estimate) -> tuple[bool, str | None]:
    """Whether a program joins OpenEvolve's elite list, and the elite it replaces.

    Each island keeps its best accepted programs as elites, at most `max(1, archive_limit // islands)` of them (its
    share). The elites of an island are the programs of the list whose `metadata["island"]` is that island. With the
    candidate's island and its elites, the cases are, in order:

    1. The candidate is an elite already: `(False, None)`.
    2. An elite of the island is stale, i.e., the archive does not accept it or it is no longer in the island (it
       lost its cell): `(True, <the stale elite with the lowest id>)`.
    3. The island has fewer elites than its share: `(True, None)` when the list has room. When the list is full, the
       elite with the lowest fitness of the island with the most elites (on a tie, the island whose elites include the
       lowest program id) is replaced, and without an elite of another island the decision is `(False, None)`.
    4. The island is at its share: its elite with the lowest fitness is replaced when the candidate's fitness is
       higher, else `(False, None)`.

    Acceptance and fitness come from the archive's latest results and never from OpenEvolve's stored metrics. A call
    makes at most one estimate per elite and one for the candidate. The function never raises, and on any error it
    logs a warning and returns `(False, None)`, which OpenEvolve accepts in every state.

    Args:
        snapshot: OpenEvolve's `PopulationSnapshot` (`programs`, `islands`, `archive`, and `archive_limit` are read).
        candidate: The program's `ProgramState`, already in its island (`id`, `code`, and `metadata` are read).
        estimate: A function returning the archive's estimate of a program text.

    Returns:
        Whether to add the candidate, and the id of the elite it replaces or None.
    """
    try:
        if candidate.id in snapshot.archive:
            return False, None
        island = candidate.metadata["island"]
        share = max(1, int(snapshot.archive_limit) // max(1, len(snapshot.islands)))
        standings: dict[str, tuple[bool, float]] = {}

        def standing(program_id: str) -> tuple[bool, float]:
            if program_id not in standings:
                standings[program_id] = _standing(estimate, snapshot.programs[program_id].code)
            return standings[program_id]

        def island_of(program_id: str) -> Any:
            return snapshot.programs[program_id].metadata.get("island")

        own = sorted(program_id for program_id in snapshot.archive if island_of(program_id) == island)
        members = snapshot.islands[island] if 0 <= island < len(snapshot.islands) else frozenset()
        stale = [program_id for program_id in own if program_id not in members or not standing(program_id)[0]]
        if stale:
            return True, stale[0]
        if len(own) < share:
            if len(snapshot.archive) < int(snapshot.archive_limit):
                return True, None
            groups: dict[Any, list[str]] = {}
            for program_id in sorted(snapshot.archive):
                if island_of(program_id) != island:
                    groups.setdefault(island_of(program_id), []).append(program_id)
            if not groups:
                return False, None
            largest = min(groups.values(), key=lambda elites: (-len(elites), min(elites)))
            return True, min(largest, key=lambda program_id: (standing(program_id)[1], program_id))
        weakest = min(own, key=lambda program_id: (standing(program_id)[1], program_id))
        if _standing(estimate, candidate.code)[1] > standing(weakest)[1]:
            return True, weakest
        return False, None
    except Exception:
        logger.warning("Deciding the elite list failed; the program does not join it.", exc_info=True)
        return False, None


def choose_island(
    *,
    pending: Sequence[int],
    structures: Sequence[str],
    open_now: Collection[str] | None,
    assigned: Sequence[int],
) -> int:
    """The island that gets the next iteration.

    Among the islands whose structure is in `open_now`, the island with the fewest pending iterations is chosen, then
    the one with the fewest iterations assigned in this run, then the one with the lowest index. Every island counts
    as open when `open_now` is None (the service did not answer) or gives no island's structure.

    Args:
        pending: The number of pending iterations of each island, by island index.
        structures: The structure of each island, by island index.
        open_now: The structures that still have a candidate to evaluate, or None.
        assigned: The number of iterations assigned to each island in this run, by island index.

    Returns:
        The island index.
    """
    islands = list(range(len(pending)))
    candidates = [] if open_now is None else [
        island for island in islands if island < len(structures) and structures[island] in open_now
    ]

    def order(island: int) -> tuple[int, int, int]:
        return pending[island], assigned[island] if island < len(assigned) else 0, island

    return min(candidates or islands, key=order)


@dataclass
class IslandSelector:
    """The island selector of a run, which asks the service for the open structures at each iteration.

    The selector never raises. Any error, and any reply without `"structures"`, counts as no answer, under which
    every island is open. It logs one line at INFO level when the structure of an island first drops out of the
    service's answer.

    Attributes:
        structures: The structure of each island, by island index.
        open_structures: A function returning the service's reply to the `open` operation.
        assigned: The number of iterations assigned to each island in this run.
    """

    structures: Sequence[str]
    open_structures: Callable[[], Mapping[str, Any]]
    assigned: list[int] = field(default_factory=list)
    _closed: set[str] = field(default_factory=set, init=False, repr=False)

    def __call__(self, context: Any) -> int:
        try:
            pending = list(context.pending_counts)
        except Exception:
            pending = [0] * len(self.structures)
        if len(self.assigned) < len(pending):
            self.assigned.extend([0] * (len(pending) - len(self.assigned)))
        try:
            reply = self.open_structures()
            open_now = None if "structures" not in reply else {str(item) for item in reply["structures"]}
        except Exception:
            logger.warning("The evaluation service did not answer which structures are open.", exc_info=True)
            open_now = None
        if open_now is not None:
            for structure in dict.fromkeys(self.structures):
                if structure not in open_now and structure not in self._closed:
                    self._closed.add(structure)
                    logger.info("Structure %r has no candidate left to evaluate; its islands get no further "
                                "iteration.", structure)
        try:
            island = choose_island(pending=pending, structures=self.structures, open_now=open_now,
                                   assigned=self.assigned)
        except Exception:
            logger.warning("Choosing an island failed; the iteration goes to island 0.", exc_info=True)
            island = 0
        if island < len(self.assigned):
            self.assigned[island] += 1
        return island


def migration_due(*, snapshot: Any, structures: Sequence[str]) -> bool:
    """Whether programs migrate now: by OpenEvolve's interval, and only when a structure has two islands.

    The interval is OpenEvolve's own trigger, i.e., the largest island generation is at least `migration_interval`
    past the generation of the last migration. Both counters are in OpenEvolve's checkpoints, so a resumed run
    continues from them. The function keeps no state and never raises, and on any error it logs a warning and
    returns False.

    Args:
        snapshot: OpenEvolve's `PopulationSnapshot` (`generations`, `last_migration_generation`, and
            `migration_interval` are read).
        structures: The structure of each island, by island index.

    Returns:
        The decision.
    """
    try:
        if len(set(structures)) == len(structures):
            return False
        return max(snapshot.generations) - snapshot.last_migration_generation >= snapshot.migration_interval
    except Exception:
        logger.warning("Deciding whether programs migrate failed; they do not migrate now.", exc_info=True)
        return False


def migration_moves(*, snapshot: Any, structures: Sequence[str], estimate: Estimate) -> list[tuple[str, int]]:
    """The moves of one migration, each a program id and its target island.

    The islands of one structure, in index order, form a ring. For each structure with two or more islands, each
    island sends its program with the highest fitness (on a tie, the lowest id) among those that are not migrant copies
    and that the archive accepts with a positive fitness, to the next island of the ring. An island without such a
    program sends nothing, and a structure with one island is in no move. The function never raises, and on any
    error it logs a warning and returns no move.

    Args:
        snapshot: OpenEvolve's `PopulationSnapshot` (`islands` and `programs` are read).
        structures: The structure of each island, by island index.
        estimate: A function returning the archive's estimate of a program text.

    Returns:
        The moves.
    """
    try:
        rings: dict[str, list[int]] = {}
        for island, structure in enumerate(structures):
            rings.setdefault(structure, []).append(island)
        moves: list[tuple[str, int]] = []
        for ring in rings.values():
            if len(ring) < 2:
                continue
            for position, island in enumerate(ring):
                best: tuple[float, str] | None = None
                for program_id in snapshot.islands[island]:
                    program = snapshot.programs.get(program_id)
                    if program is None or program.metadata.get("migrant"):
                        continue
                    accepted, fitness = _standing(estimate, program.code)
                    if not accepted or fitness <= 0.0:
                        continue
                    if best is None or fitness > best[0] or (fitness == best[0] and program_id < best[1]):
                        best = (fitness, program_id)
                if best is not None:
                    moves.append((best[1], ring[(position + 1) % len(ring)]))
        return moves
    except Exception:
        logger.warning("Choosing the programs of a migration failed; no program migrates.", exc_info=True)
        return []


def latest_checkpoint(output_dir: str | Path) -> str | None:
    """The checkpoint directory with the highest iteration under `<output_dir>/checkpoints`, or None."""
    root = Path(output_dir) / "checkpoints"
    if not root.is_dir():
        return None
    found = []
    for path in root.iterdir():
        match = re.fullmatch(r"checkpoint_(\d+)", path.name)
        if match is not None and path.is_dir():
            found.append((int(match.group(1)), path))
    return str(max(found)[1]) if found else None


def main(argv: list[str] | None = None) -> int:
    """Run OpenEvolve on a run directory written by `write_run_files`.

    Returns:
        The exit code.
    """
    import yaml

    from steerability.optimization.search.openevolve import ISLANDS_FILE, OUTPUT_DIR, require_openevolve

    logging.basicConfig(level=logging.INFO)
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        logger.error("usage: python -m steerability.optimization.search._openevolve_controller <run_dir>")
        return 2
    require_openevolve()
    from openevolve.api import run_evolution
    from openevolve.controller import EvolutionFailedError
    from openevolve.population import ArchiveDecision, MigrationMove, PopulationStrategy

    run_dir = Path(arguments[0])
    address = os.environ[ADDRESS_ENV]
    authkey = bytes.fromhex(os.environ[KEY_ENV])
    records = json.loads((run_dir / ISLANDS_FILE).read_text(encoding="utf-8"))
    structures = [record["structure"] for record in sorted(records, key=lambda record: record["island"])]
    admitted = Admitted()

    def estimate(code: str) -> Mapping[str, Any]:
        return call(address, authkey, {"op": "estimate", "program": code})

    selector = IslandSelector(structures=structures, open_structures=lambda: call(address, authkey, {"op": "open"}))

    strategy = PopulationStrategy(
        archive=lambda snapshot, candidate: ArchiveDecision(
            *archive_decision(snapshot=snapshot, candidate=candidate, estimate=estimate),
        ),
        admit=lambda snapshot, candidate, island: admit_program(
            snapshot=snapshot,
            candidate=candidate,
            island=island,
            structures=structures,
            admitted=admitted,
            estimate=estimate,
        ),
        replace_cell=lambda snapshot, candidate, incumbent, island: replace_program(
            candidate=candidate,
            incumbent=incumbent,
            estimate=estimate,
        ),
        migration_due=lambda snapshot: migration_due(snapshot=snapshot, structures=structures),
        migrate=lambda snapshot: [
            MigrationMove(program_id=program, target_island=island)
            for program, island in migration_moves(snapshot=snapshot, structures=structures, estimate=estimate)
        ],
    )
    config_path = run_dir / "config.yaml"
    iterations = int(yaml.safe_load(config_path.read_text(encoding="utf-8"))["max_iterations"])
    output_dir = run_dir / OUTPUT_DIR
    arguments_of_run = {
        "initial_program": str(run_dir / "initial_program.txt"),
        "evaluator": str(run_dir / "evaluator.py"),
        "config": str(config_path),
        "iterations": iterations,
        "output_dir": str(output_dir),
        "cleanup": False,
        "population_strategy": strategy,
        "island_selector": selector,
    }
    checkpoint = latest_checkpoint(output_dir)
    try:
        run_evolution(**arguments_of_run, checkpoint_path=checkpoint)
    except EvolutionFailedError:
        raise
    except Exception:
        if checkpoint is None:
            raise
        logger.warning("Resuming from checkpoint %s failed; starting without it (results are memoized in the store).",
                       checkpoint, exc_info=True)
        run_evolution(**arguments_of_run, checkpoint_path=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
