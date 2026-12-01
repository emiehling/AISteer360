"""The session of a running study, the one public entry to evaluation.

Search engines (run by `run_study`, in process or through an `EvaluationService`) and certification evaluate through
a `StudySession`. The session keeps the round counter, the limits, and the re-scoring. It starts a round that is
complete before the next evaluation takes its round, and every caller therefore advances rounds in the same way.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from steerability.algorithms.core.identity import derive_seed
from steerability.algorithms.core.product_fit import ProductFitTimeout
from steerability.algorithms.core.recipe import Recipe, RecipeError
from steerability.algorithms.core.sweeps import PipelineFactory
from steerability.optimization.evaluation import evaluator
from steerability.optimization.evaluation.archive import Archive, ArchiveView
from steerability.optimization.evaluation.evaluator import Partial, SteeringFailure, Stopped
from steerability.optimization.evaluation.plan import make_plan
from steerability.optimization.evaluation.result import Result, level_of
from steerability.optimization.findings.channel import advice, fact_sources, resolve_facts
from steerability.optimization.findings.record import record_advice
from steerability.optimization.measurement import evidence
from steerability.optimization.measurement.evidence import Batch
from steerability.optimization.measurement.stats import floor_variance, guard_band, look_sizes
from steerability.optimization.study import Candidate, Study, StudyError, StudyInfeasibleError, record_study

if TYPE_CHECKING:
    from steerability.algorithms.core.store import Store
    from steerability.algorithms.core.sweeps import Steered
    from steerability.evaluation.items import Benchmark
    from steerability.optimization.findings.contract import Advice, Finding

logger = logging.getLogger(__name__)

_VARIANCE_RATIO_RANGE = (2.0 / 3.0, 1.5)  # a ladder-to-design variance ratio outside this range is logged as a warning


def check_limit(*, name: str, value: float | None, count: bool) -> None:
    """Check that a limit is None or a non-negative number.

    Args:
        name: The limit's name, used in the message.
        value: The limit.
        count: Whether the limit is a count, which must be an integer.

    Raises:
        ValueError: If the limit is neither None nor a non-negative number (an integer for a count).
    """
    if value is None:
        return
    kinds = int if count else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not value >= 0:
        kind = "integer" if count else "number"
        raise ValueError(f"{name} must be None or a non-negative {kind}; got {value!r}.")


@dataclass(eq=False)
class _Allowance:
    """The limits of one active allowance and the session's counts when it began."""

    candidates: int | None
    generations: int | None
    seconds: float | None
    structural_fits: int | None
    recorded_at: int
    generations_at: int
    structural_fits_at: int
    started_at: float

    def over(self, *, session: StudySession, candidates: bool) -> bool:
        """Whether a limit of the allowance is spent; the candidate limit counts only when `candidates`."""
        if candidates and self.candidates is not None and session.recorded - self.recorded_at >= self.candidates:
            return True
        if self.generations is not None and session.generations - self.generations_at >= self.generations:
            return True
        return self.seconds is not None and time.monotonic() - self.started_at >= self.seconds


@dataclass(frozen=True)
class Finalist:
    """A point taken to certification.

    Attributes:
        result: The point's latest result.
        level: The point's level, used to order the finalists.
        fresh: Whether the level came from items the point had not been evaluated on.
    """

    result: Result
    level: float
    fresh: bool


class StudySession:
    """The owner of a running study: its archive, rounds, limits, and the evaluation of candidates.

    Candidates are evaluated in two parts, `screen` (stages 0 to 3, cheap rejections) and `finish` (stages 4 and 5,
    the operating point and the report), or with `evaluate`. A candidate with a recorded result is returned without
    model work. A round is complete once `settings.round_candidates` candidates are recorded in it, and `advance`
    then starts a new round with new batches and re-scores the best accepted results on them (`rescore`). The session
    calls `advance` at the start of `screen` and of `plan_finalists`. An owner of the loop may call it earlier, between
    evaluations (`EvaluationService` does once it has sent the reply of an evaluation), so the evaluation whose result
    completes a round returns before the re-scoring starts.

    Limits belong to the session object, and a restarted process counts from zero again. The session counts its
    model calls (`generations`), i.e., the rows that each measurement generated and the completions that its fits
    asked their sessions for, and the candidates it recorded (`recorded`). A fit whose control declares its
    completions (`steer_rollouts`) is held back when they do not fit into what is left (`admit_fits`), and a fit
    without a bound is counted after it ran. A trainer's own generations and a model a control loads by name are not
    counted. `max_candidates` and `max_generations` cap the two counts, and `max_seconds` runs from `start`. An
    `allowance` adds limits of its own for the span of a block (one phase of a search, for instance), and every active
    allowance applies. Once a limit is reached, `exhausted()`
    is true and `screen` returns a rejected result with reason `budget`. A candidate stopped by a limit or a deadline
    is not recorded.

    `max_structural_fits` and an allowance's `structural_fits` limit the distinct structural fits (trainings and
    merges whose products the store does not contain) that the session lets through (`admit_fits`). A spent limit stops
    single candidates and does not exhaust the session. A candidate that needs another structural fit gets a `budget`
    result that is not recorded, and candidates whose products are stored are evaluated as usual.

    `max_fit_seconds` limits the time of each structural fit. A training whose entries a new interpreter can rebuild
    runs in a child process (`PipelineFactory.prepare` with `fit_seconds`), which is stopped at the limit. Its
    candidate is recorded as `fit_failed`, and the session remembers the fit, so that a later candidate that needs the
    same training fails at once. Any other training runs in this process without a time limit, which the factory logs.

    Args:
        study: The study.
        store: The store.
        factory: The factory that steers recipes, or None to build one for the study's protocol (released by
            `close`).
        max_candidates: The number of candidates this session may record, or None.
        max_generations: The number of generations this session may run, or None.
        max_seconds: The wall time this session may run from `start`, or None.
        max_structural_fits: The number of distinct structural fits this session may let through, or None.
        max_fit_seconds: The time each structural fit may take in a child process, or None to fit in this process.
        allow_infeasible: Whether to run a study that fails the feasibility check, i.e., one whose pools give it low
            power. It waives no check of the baseline.
        findings: The findings of the run. Their facts are resolved at `start`, and the findings and facts are on
            every view (`ArchiveView.findings`, `ArchiveView.facts`). No stage of an evaluation reads them, and they
            are not part of the study's identity.

    Attributes:
        study: The study.
        store: The store.
        factory: The pipeline factory.
        archive: The study's archive.
        round_index: The current round.

    Raises:
        ValueError: If a limit is neither None nor a non-negative number (an integer for a count).
    """

    def __init__(
        self,
        study: Study,
        *,
        store: Store,
        factory: PipelineFactory | None = None,
        max_candidates: int | None = None,
        max_generations: int | None = None,
        max_seconds: float | None = None,
        max_structural_fits: int | None = None,
        max_fit_seconds: float | None = None,
        allow_infeasible: bool = False,
        findings: Sequence[Finding] = (),
    ) -> None:
        check_limit(name="max_candidates", value=max_candidates, count=True)
        check_limit(name="max_generations", value=max_generations, count=True)
        check_limit(name="max_seconds", value=max_seconds, count=False)
        check_limit(name="max_structural_fits", value=max_structural_fits, count=True)
        check_limit(name="max_fit_seconds", value=max_fit_seconds, count=False)
        self.study = study
        self.store = store
        self._owns_factory = factory is None
        self.factory = factory if factory is not None else PipelineFactory(study.protocol, store=store)
        self.archive = Archive(study, store)
        self.round_index = 0
        self.max_candidates = max_candidates
        self.max_generations = max_generations
        self.max_seconds = max_seconds
        self.max_structural_fits = max_structural_fits
        self.max_fit_seconds = max_fit_seconds
        self.allow_infeasible = allow_infeasible
        self._generations = 0
        self._structural_fits: set[str] = set()
        self._failed_fits: set[str] = set()
        self._allowances: list[_Allowance] = []
        self._recorded = 0
        self._round_count = 0
        self._rounds: dict[int, dict[str, Batch]] = {}
        self._started_at: float | None = None
        self._open: tuple[str, ExitStack, Steered] | None = None
        self._held_out_counts: dict[str, int] = {}
        self._looks: dict[str, tuple[int, int, int]] = {}
        self._findings = tuple(findings)
        self._facts: dict[str, Any] = {}
        self._reserved: dict[str, int] = {}

    def __enter__(self) -> StudySession:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def start(self) -> None:
        """Validate the study, check its feasibility, measure its baseline, and resume or open its rounds.

        The steps are:

        1. `study.validate(store)`.
        2. `evidence.feasibility` before the baseline. Without a baseline it uses raw pool sizes and the floor
           variance, and a problem it reports does not depend on what the baseline shows.
        3. With findings, their facts over every structure are resolved with one call of `factory.resolve_sources`,
           and their advice at the default candidate of each structure is logged at INFO level. A finding that
           raises an error stops the start before anything is measured, and a finding that declines changes nothing.
        4. The study and the advice are recorded (`record_study`, `record_advice`), and the baseline is measured
           (`evidence.ensure_baseline`).
        5. `evidence.feasibility` again, at the design variance and the usable pool sizes.
        6. One line per constraint is logged with its design variance, baseline variance, floor, block sizes, looks,
           band, and margin.
        7. On a store that already contains the study, `round_index` is the highest recorded round and the count of
           candidates in it is the number of first result versions recorded with it, and a complete round is
           followed by the next (`advance`). Otherwise the batches of round 0 are recorded.

        At steps 2 and 5, problems raise `StudyInfeasibleError`, unless `allow_infeasible` is True, in which case
        they are logged as a warning.

        Raises:
            ValueError: If the study does not validate.
            StudyInfeasibleError: If the study is infeasible and `allow_infeasible` is False.
            StudyError: If the baseline cannot be used.
            StoreIntegrityError: If a finding gives a statement that differs from the recorded one for the same
                arguments and facts.
        """
        if self._started_at is not None:
            return
        study, store = self.study, self.store
        study.validate(store)
        self._check_feasibility("whatever its baseline shows")
        advised = self._advise()
        record_study(store, study)
        record_advice(store=store, study=study, advice=advised)
        evidence.ensure_baseline(study, self.factory, store)
        self._check_feasibility(
            "at its measured baseline",
            "A study with another margin on the same store reuses the baseline's evidence rows and generates nothing "
            "to try it.",
        )
        self._log_sizes()
        self._rounds = evidence.load_rounds(store, study)
        if not self._rounds:
            evidence.record_round(store, study, 0, self._new_batches(0))
            self._rounds = evidence.load_rounds(store, study)
        self.round_index = max(self._rounds)
        self._round_count = self.archive.first_versions(self.round_index)
        self._started_at = time.monotonic()
        self.advance()

    def _advise(self) -> list[Advice]:
        """Resolve the facts of the findings and give their advice at the default candidate of every structure.

        The facts of every structure are resolved with one call of `factory.resolve_sources` (`fact_sources`,
        `resolve_facts`), and each piece of advice is logged at INFO level. Without findings nothing is resolved.

        Returns:
            The advice, structure by structure in the order of `study.space`.
        """
        if not self._findings:
            return []
        sources = [
            source
            for structure, template in self.study.space.items()
            for source in fact_sources(structure=structure, template=template, findings=self._findings)
        ]
        self._facts = resolve_facts(sources=sources, factory=self.factory)
        view = self.view()
        found: list[Advice] = []
        for structure in self.study.space:
            default = self.study.default_candidate(structure=structure)
            for item in advice(study=self.study, view=view, candidate=default):
                logger.info("%s %s", structure, item.line())
                found.append(item)
        return found

    def _check_feasibility(self, where: str, note: str = "") -> None:
        problems = evidence.feasibility(self.study, self.store)
        if not problems:
            return
        listed = "\n".join(f"- {problem}." for problem in problems)
        message = f"Study {self.study.name!r} is infeasible {where}:\n{listed}"
        if note:
            message += f"\n{note}"
        if not self.allow_infeasible:
            raise StudyInfeasibleError(message)
        logger.warning("%s\nIt proceeds under allow_infeasible=True.", message)

    def _log_sizes(self) -> None:
        study, store, settings = self.study, self.store, self.study.settings
        for constraint in study.constraints:
            benchmark = constraint.benchmark
            variance = evidence.design_variance(study, store, benchmark)
            ladder, last = evidence.block_sizes(study, store, benchmark)
            n_held_out = self.n_held_out(benchmark)
            band = 0.0
            if settings.guard_band and n_held_out:
                band = guard_band(math.sqrt(variance / last), math.sqrt(variance / n_held_out), alpha=settings.alpha,
                                  power=settings.power, benchmarks=len(study.constraints))
            logger.info(
                "%s: design variance %.4f (baseline %.4f, floor %.4f), last look %d, ladder block %d, looks %s, band "
                "%.2f points, margin %.2f points.", benchmark.name, variance,
                evidence.baseline_variance(study, store, benchmark) or 0.0, floor_variance(constraint.margin), last,
                ladder, self.looks(benchmark), 100 * band, 100 * constraint.margin,
            )

    def _require_started(self) -> None:
        if self._started_at is None:
            raise RuntimeError("The session is not started; call start() first.")

    def _new_batches(self, round_index: int) -> dict[str, Batch]:
        return evidence.round_batches(self.study, self.store, round_index)

    @property
    def rounds(self) -> dict[int, dict[str, Batch]]:
        """The batches of every round so far, by round index and benchmark id."""
        return self._rounds

    def batches(self, round_index: int) -> dict[str, Batch]:
        """The batches of a round, by benchmark id."""
        return self._rounds[round_index]

    def n_held_out(self, benchmark: Benchmark) -> int:
        """The number of usable held-out items of a benchmark."""
        if benchmark.id not in self._held_out_counts:
            self._held_out_counts[benchmark.id] = len(evidence.usable(self.study, self.store, benchmark, "held_out"))
        return self._held_out_counts[benchmark.id]

    def looks(self, benchmark: Benchmark) -> tuple[int, int, int]:
        """The cumulative item counts of the three looks of a confirmation on a constraint.

        They are `look_sizes` of the constraint's fresh block size (`evidence.block_sizes`), the same in every round.
        """
        if benchmark.id not in self._looks:
            self._looks[benchmark.id] = look_sizes(evidence.block_sizes(self.study, self.store, benchmark)[1])
        return self._looks[benchmark.id]

    @property
    def generations(self) -> int:
        """The number of model calls of this session.

        These are the rows its measurements generated (`measure`) and the completions its fits asked their sessions
        for (`fit`, and the steer of a measured recipe).
        """
        return self._generations

    @property
    def recorded(self) -> int:
        """The number of candidates this session recorded (their first result versions)."""
        return self._recorded

    @property
    def structural_fits(self) -> int:
        """The number of distinct structural fits this session let through (`admit_fits`)."""
        return len(self._structural_fits)

    def view(self) -> ArchiveView:
        """The proposer's view of the archive, with whether a new structural fit may run now and the run's findings.

        A new structural fit may run (`ArchiveView.fits_open`) when `max_structural_fits` and the `structural_fits`
        of every active allowance each leave room for one more. The view gives the findings of the session and the
        facts resolved at `start` (`ArchiveView.findings`, `ArchiveView.facts`).

        Returns:
            The view.
        """
        fits_open = self.max_structural_fits is None or self.structural_fits < self.max_structural_fits
        for allowance in self._allowances:
            limit = allowance.structural_fits
            if limit is not None and self.structural_fits - allowance.structural_fits_at >= limit:
                fits_open = False
        return dataclasses.replace(self.archive.view(), fits_open=fits_open, findings=self._findings, facts=self._facts)

    @contextmanager
    def allowance(
        self,
        *,
        candidates: int | None = None,
        generations: int | None = None,
        seconds: float | None = None,
        structural_fits: int | None = None,
    ) -> Iterator[None]:
        """Limit the session further for the span of a block.

        On entry the allowance notes `recorded`, `generations`, `structural_fits`, and the time. While the block runs,
        `exhausted()` is also true once the block has recorded `candidates` candidates, made `generations` model calls,
        or run for `seconds`, and a running evaluation is stopped with `budget` once the generations or the seconds
        are spent. The candidate limit is checked between evaluations, as `max_candidates` is. The block may let
        through `structural_fits` new structural fits, and a candidate that needs more gets a `budget` result without
        exhausting the session. Allowances nest, and every active allowance applies. Measurements made with
        `limited=False` ignore allowances, as they ignore the session's own limits.

        Args:
            candidates: The number of candidates the block may record, or None.
            generations: The number of model calls the block may make (rows of measurements and completions of
                fits), or None.
            seconds: The wall time the block may run, or None.
            structural_fits: The number of structural fits the block may let through, or None; 0 trains nothing.

        Yields:
            None.

        Raises:
            ValueError: If a limit is neither None nor a non-negative number (an integer for a count).
        """
        check_limit(name="candidates", value=candidates, count=True)
        check_limit(name="generations", value=generations, count=True)
        check_limit(name="seconds", value=seconds, count=False)
        check_limit(name="structural_fits", value=structural_fits, count=True)
        allowance = _Allowance(
            candidates=candidates,
            generations=generations,
            seconds=seconds,
            structural_fits=structural_fits,
            recorded_at=self._recorded,
            generations_at=self._generations,
            structural_fits_at=self.structural_fits,
            started_at=time.monotonic(),
        )
        self._allowances.append(allowance)
        try:
            yield
        finally:
            self._allowances = [active for active in self._allowances if active is not allowance]

    def _over_limits(self) -> bool:
        if self.max_generations is not None and self._generations >= self.max_generations:
            return True
        started = self._started_at
        if self.max_seconds is not None and started is not None and time.monotonic() - started >= self.max_seconds:
            return True
        return any(allowance.over(session=self, candidates=False) for allowance in self._allowances)

    def exhausted(self) -> bool:
        """Whether a limit of the session or of an active allowance is reached (candidates, generations, or time)."""
        if self.max_candidates is not None and self._recorded >= self.max_candidates:
            return True
        if any(allowance.over(session=self, candidates=True) for allowance in self._allowances):
            return True
        return self._over_limits()

    def check(self, deadline: float | None, *, limited: bool = True) -> None:
        """Raise `Stopped` when the deadline has passed or, when `limited`, a generation or time limit is reached.

        The generation and time limits are those of the session and of every active allowance.
        """
        if deadline is not None and time.monotonic() > deadline:
            raise Stopped("timeout")
        if limited and self._over_limits():
            raise Stopped("budget")

    def admit_fits(self, *, recipes: Sequence[Recipe]) -> None:
        """Let through the fits that recipes need, within the limits on structural fits and on generations.

        The fit keys of `factory.pending_structural_fits(recipes=recipes)` that the session has not let through yet
        are new structural fits. When the session or an active allowance limits generations, the fits whose controls
        declare their completions (`factory.pending_fit_rollouts`) and that are not reserved yet are new as well.
        Nothing is let through when the session's `max_structural_fits` or an active allowance's `structural_fits`
        does not cover the new structural fits, or when the generations so far, the completions reserved for fits that
        have not run yet, and the new completions exceed `max_generations` or an active allowance's `generations`.
        Otherwise the new structural fits count as let through, and the new completions are reserved until the
        session's next fit or steer returns, when what the fits asked for is in `generations`. A fit that declares no
        bound is let through while a limit leaves any room and is counted after it ran.

        Args:
            recipes: The recipes of one candidate (or one recipe).

        Raises:
            Stopped: With reason `"budget"` when a limit does not cover the new fits.
        """
        new = set(self.factory.pending_structural_fits(recipes=recipes)) - self._structural_fits
        total = self.structural_fits + len(new)
        if new and self.max_structural_fits is not None and total > self.max_structural_fits:
            raise Stopped("budget")
        for allowance in self._allowances:
            limit = allowance.structural_fits
            if new and limit is not None and total - allowance.structural_fits_at > limit:
                raise Stopped("budget")
        limited = self.max_generations is not None or any(
            allowance.generations is not None for allowance in self._allowances
        )
        rollouts: dict[str, int] = {}
        if limited:
            pending = self.factory.pending_fit_rollouts(recipes=recipes)
            rollouts = {key: bound for key, bound in pending.items() if key not in self._reserved}
        need = sum(rollouts.values())
        if need:
            held = sum(self._reserved.values())
            if self.max_generations is not None and self._generations + held + need > self.max_generations:
                raise Stopped("budget")
            for allowance in self._allowances:
                limit = allowance.generations
                if limit is not None and self._generations - allowance.generations_at + held + need > limit:
                    raise Stopped("budget")
        self._structural_fits |= new
        self._reserved.update(rollouts)

    @contextmanager
    def _fit_work(self) -> Iterator[None]:
        """Add the completions that the factory's fits ask for inside the block to `generations`.

        The reservations of `admit_fits` end with the block, also when it raises an error.
        """
        stats = getattr(self.factory, "stats", None)
        before = getattr(stats, "fit_rollouts", 0)
        try:
            yield
        finally:
            self._generations += getattr(getattr(self.factory, "stats", None), "fit_rollouts", 0) - before
            self._reserved.clear()

    def _steered(self, recipe: Recipe, *, limited: bool) -> Steered:
        if self._open is not None and self._open[0] == recipe.id:
            return self._open[2]
        if limited:
            self.admit_fits(recipes=[recipe])
        self._close_steered()
        stack = ExitStack()
        try:
            with self._fit_work():
                steered = stack.enter_context(self.factory.steered(recipe=recipe, fit_seconds=self.max_fit_seconds))
        except Exception as error:
            stack.close()
            if isinstance(error, ProductFitTimeout):
                self._failed_fits.add(error.fit_key)
            raise SteeringFailure(f"Steering recipe {recipe.id} failed ({type(error).__name__}: {error}).") from error
        self._open = (recipe.id, stack, steered)
        return steered

    def _close_steered(self) -> None:
        if self._open is not None:
            _, stack, _ = self._open
            self._open = None
            stack.close()

    def release_pipeline(self) -> None:
        """Close the steered pipeline the session keeps open between measurements of one recipe."""
        self._close_steered()

    def measure(self, recipe: Recipe, benchmark: Benchmark, item_ids: Sequence[str], deadline: float | None, *,
                limited: bool = True) -> tuple[str, int]:
        """Measure a recipe on items of a benchmark at replicate 0 with `evaluate_items`.

        The steered pipeline of the last measured recipe is kept open, and consecutive measurements of one recipe
        steer it once.

        Args:
            recipe: The recipe.
            benchmark: The benchmark.
            item_ids: The items.
            deadline: A `time.monotonic()` deadline, or None.
            limited: Whether the generation and time limits apply; the generations are counted either way.

        Returns:
            The recipe's resolved id and the number of rows this call generated.

        Raises:
            Stopped: If the deadline has passed, a limit is reached, or (when `limited`) the recipe needs a structural
                fit beyond the limits on structural fits.
            SteeringFailure: If the recipe fails to steer.
        """
        from steerability.evaluation.items import evaluate_items

        self.check(deadline, limited=limited)
        steered = self._steered(recipe=recipe, limited=limited)
        results = evaluate_items(steered, benchmark, list(item_ids), store=self.store, replicate=0)
        generated = sum(1 for result in results.values() if result.generated)
        self._generations += generated
        return steered.resolved_id, generated

    def fit(self, recipes: Sequence[Recipe]) -> None:
        """Run the fits of recipes with `factory.prepare`, closing the open steered pipeline first.

        Each structural fit is limited to `max_fit_seconds` in a child process when one can rebuild its entries. A
        structural fit that ran past the limit earlier in this session is not run again. The completions that the
        fits ask their sessions for are added to `generations`, and the reservations of `admit_fits` end.

        Raises:
            ProductFitTimeout: If a structural fit runs past `max_fit_seconds`; the session remembers its fit key.
            RuntimeError: If a recipe needs a structural fit that ran past `max_fit_seconds` earlier in this session.
        """
        with self._fit_work():
            self._close_steered()
            failed = sorted(set(self.factory.pending_structural_fits(recipes=recipes)) & self._failed_fits)
            if failed:
                raise RuntimeError(
                    f"The structural fit {failed[0]} ran past max_fit_seconds ({self.max_fit_seconds:g}) earlier in "
                    "this session, and it is not run again.",
                )
            try:
                self.factory.prepare(recipes=recipes, fit_seconds=self.max_fit_seconds)
            except ProductFitTimeout as error:
                self._failed_fits.add(error.fit_key)
                raise

    def prepare(self, candidates: Sequence[Candidate]) -> None:
        """Run the fits of a batch of candidates before any of them generates.

        The plan of each candidate that binds and has no recorded result is made, and `factory.prepare` runs once on
        the recipes of those whose structural fits the limits let through (`admit_fits`). A candidate that needs a
        structural fit beyond the limits is left out, and its evaluation returns `budget`. A candidate that needs a
        structural fit that ran past `max_fit_seconds` earlier is left out too, and its stage 1 fails. A failure is
        logged, and each candidate then fits in its own stage 1.

        Args:
            candidates: The candidates.
        """
        recipes: list[Recipe] = []
        for candidate in candidates:
            try:
                plan = make_plan(self.study, candidate)
            except RecipeError:
                continue
            if self.archive.latest(candidate_id=plan.candidate_id) is not None:
                continue
            if set(self.factory.pending_structural_fits(recipes=plan.recipes)) & self._failed_fits:
                continue
            try:
                self.admit_fits(recipes=plan.recipes)
            except Stopped:
                continue
            recipes.extend(plan.recipes)
        if not recipes:
            return
        try:
            self.fit(recipes)
        except Exception:
            logger.warning("Preparing the fits of %d candidate(s) failed; each fits in its own stage 1.",
                           len(candidates), exc_info=True)

    def screen(self, candidate: Candidate, *, proposer: str = "", deadline: float | None = None) -> Partial:
        """Run stages 0 to 3 of a candidate.

        The next round starts first when the current one is complete (`advance`), and the evaluation takes the round
        that is then current. A candidate with a recorded result returns it in `Partial.result` without model work. A
        candidate that does not bind returns an `invalid` result that is not recorded. When the session is exhausted,
        a `budget` result that is not recorded is returned. Otherwise the stages run, and a rejection in one of them is
        recorded.

        Args:
            candidate: The candidate.
            proposer: The name of the proposer.
            deadline: A `time.monotonic()` deadline checked between measurements, or None. The re-scoring of
                `advance` runs before it and is not limited by it.

        Returns:
            The partial evaluation; its `result` is set when the candidate is decided.
        """
        self._require_started()
        self.advance()
        return evaluator.screen(self, candidate, proposer=proposer, deadline=deadline)

    def finish(self, partial: Partial, *, deadline: float | None = None) -> Result:
        """Run stages 4 and 5 of a screened candidate, recording its result.

        Args:
            partial: The output of `screen`.
            deadline: A `time.monotonic()` deadline checked between measurements, or None.

        Returns:
            The result (the one `screen` decided, when set).
        """
        self._require_started()
        return evaluator.finish(self, partial, deadline=deadline)

    def evaluate(self, candidate: Candidate, *, proposer: str = "", deadline: float | None = None) -> Result:
        """Evaluate a candidate, `finish(screen(candidate))`."""
        return self.finish(self.screen(candidate, proposer=proposer, deadline=deadline), deadline=deadline)

    def record(self, candidate: Candidate, result: Result, *, proposer: str) -> Result:
        """Record a result in the archive and count a first result version in the current round.

        A round that the result completes is followed by the next at the next call of `advance`.

        Returns:
            The result.
        """
        self.archive.record(candidate, result, proposer=proposer)
        if result.version == 1:
            self._recorded += 1
            if result.round_index == self.round_index:
                self._round_count += 1
        return result

    def advance(self) -> None:
        """Start the next round when the current one is complete, and do nothing otherwise.

        A round is complete once `settings.round_candidates` candidates have their first result version recorded in
        it. The next round's batches are recorded, and the best accepted results are re-scored on them (`rescore`),
        within the session's limits and the active allowances. `screen` and `plan_finalists` call this method first.

        Raises:
            RuntimeError: If the session is not started.
        """
        self._require_started()
        if self._round_count < self.study.settings.round_candidates:
            return
        self.round_index += 1
        evidence.record_round(self.store, self.study, self.round_index, self._new_batches(self.round_index))
        self._rounds = evidence.load_rounds(self.store, self.study)
        self._round_count = self.archive.first_versions(self.round_index)
        logger.info("Study %s starts round %d.", self.study.name, self.round_index)
        self._log_variances()
        self.rescore()

    def _log_variances(self) -> None:
        """Log each constraint's design variance next to the mean variance of the ranked ladder tables."""
        study, store = self.study, self.store
        results = self.archive.results()
        low, high = _VARIANCE_RATIO_RANGE
        for constraint in study.constraints:
            name = constraint.benchmark.name
            tables = [point.capability[name] for result in results for point in result.ladder
                      if point.rank is not None and name in point.capability]
            count = sum(table.n for table in tables)
            if not count:
                continue
            mean = sum(table.n * table.variance for table in tables) / count
            design = evidence.design_variance(study, store, constraint.benchmark)
            ratio = mean / design
            log = logger.info if low <= ratio <= high else logger.warning
            log("%s: design variance %.4f, item-weighted mean variance %.4f over %d ranked ladder table(s) (ratio "
                "%.2f; the expected range is %.2f to %.2f).", name, design, mean, len(tables), ratio, low, high)

    def rescore(self) -> None:
        """Re-score the `settings.rescore_top` accepted results with the highest fitness on the current round.

        Each operating recipe is measured on the current round's fresh blocks, and its tables are rebuilt from every
        round's fresh-block items. A point that is still eligible gets a new version with the new tables and fitness.
        Otherwise, for a candidate with a solved axis, the next positions in the recorded ranking are confirmed on the
        current round's fresh blocks in turn, and a candidate with no position left gets a rejected version. A result
        whose recipe fails to steer keeps its latest version, and a warning is logged. Re-scoring stops when a
        generation or time limit is reached.
        """
        self._require_started()
        ranked = sorted(self.archive.points(), key=lambda result: (-result.fitness, result.candidate_id))
        for result in ranked[:self.study.settings.rescore_top]:
            try:
                new = evaluator.rescore_result(self, result)
            except Stopped:
                break
            except SteeringFailure:
                logger.warning("Re-scoring candidate %s failed.", result.candidate_id, exc_info=True)
                continue
            if new is not None:
                self.archive.record(self.archive.candidate(result.candidate_id), new, proposer="rescore")

    def plan_finalists(self) -> list[dict]:
        """Select the finalists and, for each, the search items its level is measured on, without measuring.

        The next round starts first when the current one is complete (`advance`). The accepted results whose gain
        lower bound (`behavior.lower(fitness_alpha)`) is at least `min_gain` are taken, and the envelope result is
        chosen at `settings.finalists` evenly spaced levels from their lowest to their highest level, without repeated
        resolved ids. For each finalist, up to `looks(benchmark)[2]` usable search items per constraint that it has no
        evidence row for are selected (in a seeded order). Its `fresh_items` are empty when fewer than
        `looks(benchmark)[1]` such items exist on some constraint.

        Returns:
            One record per finalist, `{"candidate_id", "version", "fresh_items", "level": None, "fresh": False}`,
            whose `fresh_items` map a constraint's benchmark id to its item ids.
        """
        self._require_started()
        self.advance()
        settings = self.study.settings
        candidates = [
            result for result in self.archive.points()
            if result.operating.behavior.lower(settings.fitness_alpha) >= settings.min_gain
            and result.level is not None
        ]
        if not candidates:
            return []
        levels = [result.level for result in candidates]
        low, high = min(levels), max(levels)
        count = settings.finalists
        targets = [low + (high - low) * index / (count - 1) for index in range(count)] if count > 1 else [low]
        unique: dict[str, Result] = {}
        for result in self.archive.envelope(targets, among=candidates):
            if result is not None and result.operating.resolved_id not in unique:
                unique[result.operating.resolved_id] = result
        return [
            {"candidate_id": result.candidate_id, "version": result.version, "fresh_items": self._fresh_items(result),
             "level": None, "fresh": False}
            for result in unique.values()
        ]

    def _fresh_items(self, result: Result) -> dict[str, list[str]]:
        study, store = self.study, self.store
        selections: dict[str, list[str]] = {}
        for constraint in study.constraints:
            benchmark = constraint.benchmark
            looks = self.looks(benchmark)
            measured = evidence.point_rows(study, store, result.operating.resolved_id, benchmark)
            pool = sorted(evidence.usable(study, store, benchmark, "search"))
            order = random.Random(derive_seed(study.seed, "finalist", benchmark.id)).sample(pool, len(pool))
            available = [item for item in order if item not in measured]
            if len(available) < looks[1]:
                return {}
            selections[benchmark.id] = available[:looks[2]]
        return selections

    def finalists(self, plan: Sequence[Mapping] | None = None) -> list[Finalist]:
        """The points to take to certification, safest first.

        Each finalist of the plan (`plan_finalists()` when None) is measured on its recorded `fresh_items`, and its
        level comes from exactly those items (`fresh` is set). A finalist without fresh items, or whose candidate
        cannot be rebuilt, keeps its pooled level, which is logged. Measurement reuses stored rows, and a second call
        with the same plan after an interruption measures the same items.

        Args:
            plan: Records from `plan_finalists`, or None.

        Returns:
            The finalists, ordered by level, lowest first.

        Raises:
            StudyError: If a planned result version is not in the archive.
        """
        self._require_started()
        if plan is None:
            plan = self.plan_finalists()
        finalists = []
        for record in plan:
            versions = {result.version: result for result in self.archive.versions(record["candidate_id"])}
            result = versions.get(int(record["version"]))
            if result is None or result.operating is None:
                raise StudyError(f"Finalist {record['candidate_id']} version {record['version']} is not in the "
                                 "archive.")
            level, fresh = self._fresh_level(result, record.get("fresh_items") or {})
            finalists.append(Finalist(result, level, fresh))
        return sorted(finalists, key=lambda finalist: (finalist.level, finalist.result.candidate_id))

    def _fresh_level(self, result: Result, fresh_items: Mapping[str, Sequence[str]]) -> tuple[float, bool]:
        study, store = self.study, self.store
        if not study.constraints:
            return result.level, False
        if not fresh_items:
            logger.info("Finalist %s keeps its pooled level %.3f (too few unmeasured search items).",
                        result.candidate_id, result.level)
            return result.level, False
        candidate = self.archive.candidate(result.candidate_id)
        try:
            recipe = evaluator.recipe_at(make_plan(study, candidate), result.operating.position)
        except (RecipeError, AttributeError):
            logger.info("Finalist %s cannot be rebuilt; it keeps its pooled level %.3f.", result.candidate_id,
                        result.level)
            return result.level, False
        by_id = {constraint.benchmark.id: constraint.benchmark for constraint in study.constraints}
        capability = {}
        for benchmark_id, items in fresh_items.items():
            benchmark = by_id[benchmark_id]
            resolved, _ = self.measure(recipe, benchmark, list(items), None, limited=False)
            capability[benchmark.name] = evidence.paired(study, store, resolved, benchmark, list(items))
        margins = {constraint.benchmark.name: constraint.margin for constraint in study.constraints}
        return level_of(capability, margins), True

    def close(self) -> None:
        """Close the open steered pipeline, and release the factory if the session built it."""
        self._close_steered()
        if self._owns_factory:
            self.factory.release()


__all__ = ["Finalist", "StudySession", "check_limit"]
