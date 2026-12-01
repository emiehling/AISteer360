"""Tests for findings: their contract, the channel, and `advise_space` (`optimization/findings/`, `space.py`)."""
from dataclasses import dataclass

import pytest

pytest.importorskip("inspect_ai")

import json
import logging

from datasets import Dataset

from steerability.algorithms.core.fits import source_digest
from steerability.algorithms.core.recipe import Choice, Interval, Template, entry
from steerability.algorithms.core.store import Store, StoreIntegrityError
from steerability.algorithms.input_control.system_prompt.control import SystemPrompt
from steerability.algorithms.state_control.caa.control import CAA
from steerability.algorithms.structural_control.load_lora.control import LoadLoRA
from steerability.algorithms.structural_control.wrappers.trl.sfttrainer.control import SFT
from steerability.optimization import Candidate, advise_space, optional, structures
from steerability.optimization.evaluation.archive import ArchiveView
from steerability.optimization.evaluation.session import StudySession
from steerability.optimization.findings import Advice, LoRACapacity, Statement, channel, finding_report
from steerability.optimization.findings.channel import (
    advice,
    advise_template,
    fact_sources,
    moved,
    place,
    preferred_candidate,
)
from steerability.optimization.findings.contract import finding_id
from steerability.optimization.findings.record import load_advice
from steerability.optimization.search.loop import SearchPhase, run_study
from steerability.optimization.search.proposers import AdvisedProposer, GridProposer
from steerability.optimization.study import dumps
from tests.optimization.helpers import (
    PAIRS,
    RAW,
    StubFactory,
    Truth,
    argument,
    build_study,
    caa_template,
    protocol,
)

DATASET = Dataset.from_dict({"text": ["a formal reply", "another formal reply"]})
LAYERS = (1, 2, 4, 8, 16)
NEAR = dict(value=2.745, low=1.37, high=5.49, log=True)


@dataclass
class _Size:
    """A fit source of the tests, resolved by `StubFactory.resolve_sources`."""

    label: str


class _Fixed:
    """A finding about CAA that gives fixed statements and needs no fact."""

    name = "fixed"
    version = "1"
    reference = "https://example.org/fixed"
    limits = "Synthetic."
    methods = ("state_control/caa",)

    def __init__(self, *statements, needs=True, fail=None):
        self.statements = statements
        self.declines = not needs
        self.fail = fail
        self.asked: list[tuple[str, dict]] = []

    def needs(self, *, method, arguments):
        if self.fail == "needs":
            raise RuntimeError("needs broke")
        self.asked.append((method, dict(arguments)))
        return None if self.declines else {}

    def advise(self, *, arguments, facts):
        if self.fail == "advise":
            raise RuntimeError("advise broke")
        return list(self.statements)


class _Sized(_Fixed):
    """A finding about CAA that needs one fact and states the layer it gives."""

    name = "sized"

    def needs(self, *, method, arguments):
        super().needs(method=method, arguments=arguments)
        return {"size": _Size(label="pairs")}

    def advise(self, *, arguments, facts):
        return [Statement(argument="layer_id", value=float(facts["size"]), low=1.0, high=4.0, log=True,
                          numbers={"size": facts["size"]}, because="The size is {size:.0f}.")]


class _Modules(_Fixed):
    """A finding about SFT that says which `target_modules` fit."""

    name = "modules"
    methods = ("structural_control/sft",)

    def advise(self, *, arguments, facts):
        return [Statement(argument="target_modules", fits=arguments["target_modules"] != ["v_proj"])]


def _caa(layer_id=Choice(values=LAYERS), multiplier=Interval(0.0, 3.0)):
    return entry(CAA, data=PAIRS, train_spec=RAW, layer_id=layer_id, multiplier=multiplier)


def _template(*entries):
    return Template(entries=entries)


def _defaults(template):
    assignment = {}
    for axis in template.axes().values():
        assignment.update(axis.default())
    return assignment


def _advise(template, findings, *, facts=None, structure="s"):
    return advise_template(structure=structure, template=template, assignment=_defaults(template), findings=findings,
                           facts=facts or {})


def test_a_statement_is_placed_on_a_choice_nearest_first():
    assert place(statement=Statement(argument="r", **NEAR), offered=LAYERS) == (2, (2, 4), "inside")


def test_a_choice_outside_the_range_reports_its_side():
    statement = Statement(argument="r", value=0.441, low=0.22, high=0.882, log=True)
    assert place(statement=statement, offered=(8, 32)) == (8, (), "above")
    assert place(statement=Statement(argument="r", value=50.0, low=25.0, high=100.0, log=True),
                 offered=(8, 16)) == (16, (), "below")


def test_a_statement_is_placed_on_an_interval():
    statement = Statement(argument="r", **NEAR)
    assert place(statement=statement, offered=Interval(1, 64, log=True, integer=True)) == (3, (3, 2, 5), "inside")
    assert place(statement=statement, offered=Interval(8, 64)) == (8, (), "above")
    with pytest.raises(TypeError, match="not a number"):
        place(statement=statement, offered=("a", "b"))


def test_a_fixed_argument_is_placed_as_its_one_value():
    (advice,) = _advise(_template(_caa(layer_id=16)), [_Fixed(Statement(argument="layer_id", **NEAR))])
    assert (advice.path, advice.bound, advice.prefer, advice.values, advice.offered) == (
        "caa.layer_id", 16, 16, (), "above",
    )


def test_a_member_of_a_shared_axis_is_placed_by_position():
    shared = _caa(
        layer_id=Choice(values=LAYERS, ordered=True, axis="depth"),
        multiplier=Choice(values=(2.5, 2.0, 1.5, 1.0, 0.5), ordered=True, axis="depth"),
    )
    (advice,) = _advise(_template(shared), [_Fixed(Statement(argument="layer_id", **NEAR))])
    assert (advice.bound, advice.prefer, advice.values, advice.offered) == (1, 2, (2, 4), "inside")
    assert advice.at == {"caa.multiplier": 2.5}
    (multiplier,) = _advise(_template(shared), [_Fixed(Statement(argument="multiplier", value=1.0, low=0.9,
                                                                  high=1.6))])
    assert (multiplier.prefer, multiplier.values) == (1.0, (1.0, 1.5))


def _sft(target_modules):
    return entry(SFT, name="lora", train_dataset=DATASET, use_peft=True, target_modules=target_modules)


def test_a_verdict_is_asked_at_each_value_of_the_range():
    modules = (["q_proj"], ["v_proj"], ["q_proj", "v_proj"])
    (fits,) = _advise(_template(_sft(Choice(values=modules))), [_Modules()])
    assert (fits.bound, fits.prefer, fits.offered) == (["q_proj"], ["q_proj"], "inside")
    assert fits.values == (["q_proj"], ["q_proj", "v_proj"])
    (unfit,) = _advise(_template(_sft(Choice(values=(["v_proj"], *modules[::2])))), [_Modules()])
    assert (unfit.bound, unfit.prefer) == (["v_proj"], ["q_proj"])
    (none,) = _advise(_template(_sft(Choice(values=(["v_proj"],)))), [_Modules()])
    assert (none.values, none.prefer, none.offered) == ((), ["v_proj"], "outside")
    assert '["q_proj", "v_proj"]' in fits.line()


def test_a_statement_has_exactly_one_form():
    for statement in (Statement(argument="layer_id", value=2.0, low=1.0, high=4.0, fits=True),
                      Statement(argument="layer_id")):
        with pytest.raises(ValueError, match="exactly one form") as raised:
            _advise(_template(_caa()), [_Fixed(statement)])
        assert any("fixed/1" in note for note in raised.value.__notes__)


def test_a_finding_is_asked_about_the_entries_of_its_methods_with_defaults_filled_in():
    finding = _Modules(needs=False)
    lora = entry(SFT, name="lora", train_dataset=DATASET, use_peft=True, r=Choice(values=(8, 32)))
    template = _template(lora, entry(SystemPrompt, text="be formal"))
    assert _advise(template, [finding]) == []
    ((method, arguments),) = finding.asked
    assert method == "structural_control/sft"
    assert arguments["target_modules"] == ["q_proj", "v_proj"] and arguments["r"] == 8


def test_a_finding_that_declines_gives_no_advice_and_resolves_nothing():
    factory = StubFactory(protocol=protocol())
    space = structures(optional(_caa()), optional(entry(SystemPrompt, name="prompt", text="be formal")))
    assert advise_space(space=space, findings=[_Fixed(needs=False)], factory=factory) == []
    assert factory.resolved == []


def test_a_finding_without_its_facts_gives_no_advice():
    assert _advise(_template(_caa()), [_Sized()], facts={"other": 3.0}) == []


@pytest.mark.parametrize("stage", ["needs", "advise"])
def test_a_finding_that_raises_stops_advise_space_and_the_error_names_it(stage):
    space = {"caa": _template(_caa())}
    with pytest.raises(RuntimeError, match=f"{stage} broke") as raised:
        advise_space(space=space, findings=[_Fixed(Statement(argument="layer_id", **NEAR), fail=stage)],
                     factory=StubFactory(protocol=protocol()))
    (note,) = raised.value.__notes__
    assert "fixed/1" in note and "'caa'" in note


def test_a_statement_whose_numbers_hold_a_string_is_refused():
    statement = Statement(argument="layer_id", numbers={"bits": "many"}, because="{bits}", **NEAR)
    with pytest.raises(TypeError, match="'bits'"):
        _advise(_template(_caa()), [_Fixed(statement)])


def test_an_entry_trained_on_other_weights_is_not_asked(caplog):
    caa = _Fixed(Statement(argument="layer_id", **NEAR))
    loader = entry(LoadLoRA, name="adapter", path="/tmp/adapter", base_model="synthetic-model")
    with caplog.at_level("INFO", logger="steerability.optimization.findings.channel"):
        assert _advise(_template(loader, _caa()), [caa]) == []
    assert caa.asked == [] and "is fitted after a structural entry" in caplog.text
    modules = _Modules(needs=False)
    second = entry(SFT, name="second", train_dataset=DATASET, use_peft=True)
    _advise(_template(_sft(Choice(values=(["q_proj"],))), second), [modules])
    assert len(modules.asked) == 1


def test_the_same_entry_in_two_structures_gives_advice_for_each():
    factory = StubFactory(protocol=protocol())
    factory.source_values[source_digest(_Size(label="pairs"))] = 2.0
    space = structures(optional(_caa()), optional(entry(SystemPrompt, name="prompt", text=Choice(("a", "b")))))
    advice = advise_space(space=space, findings=[_Sized()], factory=factory)
    assert [item.structure for item in advice] == ["caa", "prompt+caa"]
    assert factory.resolved == [[source_digest(_Size(label="pairs"))]]
    assert all(item.facts == (source_digest(_Size(label="pairs")),) for item in advice)
    assert advice[0].prefer == 2 and advice[0].sentence == "The size is 2."


def test_advice_says_what_was_bound_and_at_which_values_of_the_other_ranges():
    factory = StubFactory(protocol=protocol())
    (advice,) = advise_space(space={"caa": _template(_caa())},
                             findings=[_Fixed(Statement(argument="layer_id", **NEAR))], factory=factory)
    assert (advice.bound, advice.at, advice.searched) == (1, {"caa.multiplier": 1.5}, None)
    assert advice.finding == "fixed/1" and advice.reference == "https://example.org/fixed"


def test_the_line_of_a_piece_of_advice_depends_on_the_record_alone():
    first, second = (_advise(_template(_caa()), [_Fixed(Statement(argument="layer_id", **NEAR))])[0]
                     for _ in range(2))
    assert first == second and first.line() == second.line()
    line = first.line()
    for part in ("`caa.layer_id`", "`fixed/1`", "https://example.org/fixed", "Synthetic.", "1.37", "5.49"):
        assert part in line
    assert isinstance(first, Advice)


def test_a_finding_id_names_the_arguments_that_differ_from_their_defaults():
    assert finding_id(LoRACapacity()) == "lora-capacity/1"
    assert finding_id(LoRACapacity(seed=0)) == "lora-capacity/1"
    sampled = finding_id(LoRACapacity(max_examples=500))
    assert sampled.startswith("lora-capacity/1#") and len(sampled.partition("#")[2]) == 8
    assert sampled != finding_id(LoRACapacity(max_examples=400))


def test_advise_space_changes_neither_the_space_nor_a_study_id(tmp_path):
    space = structures(optional(_caa()), optional(entry(SystemPrompt, name="prompt", text=Choice(("a", "b")))))
    store = Store.open(root=tmp_path / "store")
    before = build_study(store=store, truth=lambda recipe, item_id: Truth(), space=space).id
    template_ids = {name: template.id for name, template in space.items()}
    advise_space(space=space, findings=[_Fixed(Statement(argument="layer_id", **NEAR))],
                 factory=StubFactory(protocol=protocol()))
    assert {name: template.id for name, template in space.items()} == template_ids
    assert build_study(store=store, truth=lambda recipe, item_id: Truth(), space=space).id == before


def _by_layer(recipe, item_id):
    layer = argument(recipe, "state_control/caa", "layer_id")
    if layer is None:
        return Truth(gain=0.05)
    return Truth(gain=0.05 + 0.02 * LAYERS.index(layer))


def _study(store, space=None, truth=_by_layer, **options):
    space = space if space is not None else {"caa": caa_template(layer_id=Choice(values=LAYERS))}
    return build_study(store=store, truth=truth, space=space, **options)


def _layer(layer_id, structure="caa"):
    return Candidate(structure=structure, values={"caa.layer_id": layer_id})


def _near():
    return _Fixed(Statement(argument="layer_id", **NEAR))


def _started(study, store, findings, factory=None):
    session = StudySession(study=study, store=store, factory=factory or StubFactory(protocol=study.protocol),
                           findings=findings)
    session.start()
    return session


def _rows(store):
    return store.execute("SELECT finding, structure, path, facts FROM advice ORDER BY rowid").fetchall()


def test_advice_at_a_candidate_marks_what_the_study_searches(tmp_path):
    space = {"caa": caa_template(layer_id=Choice(values=LAYERS)), "fixed": caa_template(layer_id=4)}
    study = _study(Store.open(root=tmp_path / "store"), space=space)
    finding = _Fixed(Statement(argument="layer_id", **NEAR), Statement(argument="multiplier", value=1.0, low=0.5,
                                                                        high=2.0))
    view = ArchiveView(entries=(), findings=(finding,))
    searched = advice(study=study, view=view, candidate=_layer(8))
    assert {item.path: item.searched for item in searched} == {"caa.layer_id": True, "caa.multiplier": False}
    assert (searched[0].bound, searched[0].where()) == (8, "above")
    fixed = advice(study=study, view=view, candidate=Candidate(structure="fixed", values={}))
    assert {item.path: item.searched for item in fixed} == {"caa.layer_id": False, "caa.multiplier": False}
    assert advice(study=study, view=ArchiveView(entries=()), candidate=_layer(8)) == []


def _shared_study(store):
    shared = caa_template(
        Choice(values=(2.5, 2.0, 1.5, 1.0, 0.5), ordered=True, axis="depth"),
        layer_id=Choice(values=LAYERS, ordered=True, axis="depth"),
    )
    return _study(store, space={"caa": shared}, searched={"@depth"})


def test_a_candidate_takes_an_advised_value_on_its_own_axis_and_on_a_shared_one(tmp_path):
    store = Store.open(root=tmp_path / "store")
    own = moved(study=_study(store), candidate=_layer(1), path="caa.layer_id", value=4)
    assert own == _layer(4)
    study = _shared_study(Store.open(root=tmp_path / "shared"))
    expected = Candidate(structure="caa", values={"caa.layer_id": 4, "caa.multiplier": 1.5})
    by_member = moved(study=study, candidate=Candidate(structure="caa", values={"caa.layer_id": 1,
                                                                               "caa.multiplier": 2.5}),
                      path="caa.layer_id", value=4)
    by_key = moved(study=study, candidate=Candidate(structure="caa", values={"@depth": 0}), path="caa.layer_id",
                   value=4)
    assert by_member == expected and by_key == expected
    assert study.candidate_id(candidate=by_key) == study.candidate_id(candidate=Candidate("caa", {"@depth": 2}))
    with pytest.raises(ValueError, match="no position"):
        moved(study=study, candidate=by_key, path="caa.layer_id", value=3)


def test_a_shared_axis_is_moved_once(tmp_path):
    study = _shared_study(Store.open(root=tmp_path / "store"))
    finding = _Fixed(Statement(argument="layer_id", **NEAR), Statement(argument="multiplier", value=0.5, low=0.4,
                                                                        high=0.6))
    view = ArchiveView(entries=(), findings=(finding,))
    preferred = preferred_candidate(study=study, view=view, candidate=study.default_candidate(structure="caa"))
    assert preferred == Candidate(structure="caa", values={"caa.layer_id": 2, "caa.multiplier": 2.0})


class _PerLayer(_Fixed):
    """A finding about CAA that needs one fact per layer and normalization."""

    name = "per-layer"

    def needs(self, *, method, arguments):
        return {"size": _Size(label=f"{arguments['layer_id']}-{arguments['normalize_vector']}")}

    def advise(self, *, arguments, facts):
        return []


def _two_ranges():
    return Template(entries=(entry(CAA, data=PAIRS, train_spec=RAW, layer_id=Choice(values=LAYERS),
                                   normalize_vector=Choice(values=(False, True)), multiplier=Interval(0.0, 3.0)),))


def test_fact_sources_cover_every_combination_of_an_entrys_discrete_ranges():
    sources = fact_sources(structure="caa", template=_two_ranges(), findings=[_PerLayer()])
    assert sorted(source.label for source in sources) == sorted(
        f"{layer}-{normalize}" for layer in LAYERS for normalize in (False, True)
    )


def test_fact_sources_stop_enumerating_above_the_limit(monkeypatch, caplog):
    monkeypatch.setattr(channel, "FACT_COMBINATIONS", 4)
    with caplog.at_level(logging.WARNING, logger="steerability.optimization.findings.channel"):
        sources = fact_sources(structure="caa", template=_two_ranges(), findings=[_PerLayer()])
    assert sorted(source.label for source in sources) == sorted(
        [f"{layer}-False" for layer in LAYERS] + ["1-True"]
    )
    assert "has 10 combinations" in caplog.text


def _sized_factory(study, label="pairs", value=2.0):
    factory = StubFactory(protocol=study.protocol)
    factory.source_values[source_digest(_Size(label=label))] = value
    return factory


class _Labeled(_Sized):
    """A finding that needs a fact whose label it is given."""

    def __init__(self, label, **options):
        super().__init__(**options)
        self.label = label

    def needs(self, *, method, arguments):
        return {"size": _Size(label=self.label)}


def test_a_second_start_resolves_no_fact_and_writes_no_row(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    first = _started(study, store, [_Sized()], factory=_sized_factory(study))
    rows = _rows(store)
    assert len(rows) == 1 and first.view().facts
    second_factory = _sized_factory(study)
    second = _started(study, store, [_Sized()], factory=second_factory)
    assert _rows(store) == rows and second.view().facts == first.view().facts


def test_the_same_finding_with_another_statement_raises(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    _started(study, store, [_near()])
    close = dict(NEAR, value=NEAR["value"] * (1 + 1e-12))
    _started(study, store, [_Fixed(Statement(argument="layer_id", **close))])
    assert len(_rows(store)) == 1
    with pytest.raises(StoreIntegrityError, match="must change its version"):
        _started(study, store, [_Fixed(Statement(argument="layer_id", **dict(NEAR, value=3.0)))])


def test_recomputed_facts_write_a_new_row_and_the_report_reads_the_latest(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    _started(study, store, [_Labeled("old")], factory=_sized_factory(study, label="old", value=2.0))
    _started(study, store, [_Labeled("new")], factory=_sized_factory(study, label="new", value=4.0))
    assert len(_rows(store)) == 2
    (latest,) = load_advice(store=store, study=study)
    assert latest.statement.value == 4.0 and latest.facts == (source_digest(_Size(label="new")),)
    (report,) = finding_report(study=study, store=store)
    assert report.advice == latest


@pytest.mark.parametrize("stage", ["needs", "advise"])
def test_a_finding_that_raises_stops_start_before_the_baseline(tmp_path, stage):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    factory = StubFactory(protocol=study.protocol)
    with pytest.raises(RuntimeError, match=f"{stage} broke") as raised:
        _started(study, store, [_Fixed(Statement(argument="layer_id", **NEAR), fail=stage)], factory=factory)
    assert factory.steered_recipes == [] and any("fixed/1" in note for note in raised.value.__notes__)


def test_a_finding_that_declines_changes_nothing(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    session = _started(study, store, [_Fixed(needs=False)])
    assert _rows(store) == [] and session.view().findings
    assert preferred_candidate(study=study, view=session.view(), candidate=_layer(1)) == _layer(1)


def _results(archive):
    return [{key: value for key, value in result.to_json().items() if key != "seconds"} for result in archive.results()]


def test_the_evaluator_does_not_see_a_finding(tmp_path):
    initial = [_layer(1), _layer(8)]
    stores = {name: Store.open(root=tmp_path / name) for name in ("with", "without")}
    archives = {}
    ids = {}
    for name, store in stores.items():
        study = _study(store)
        ids[name] = study.id
        archives[name] = run_study(study=study, phases=[], store=store, initial_candidates=initial,
                                   factory=StubFactory(protocol=study.protocol),
                                   findings=[_near()] if name == "with" else ())
    assert ids["with"] == ids["without"]
    assert _results(archives["with"]) == _results(archives["without"])


def test_a_wrong_finding_costs_candidates_and_nothing_else(tmp_path):
    best = {}
    for name in ("advised", "grid"):
        store = Store.open(root=tmp_path / name)
        study = _study(store)
        phases = [SearchPhase(engine=GridProposer(study=study))]
        if name == "advised":
            phases.insert(0, SearchPhase(engine=AdvisedProposer(study=study)))
        archive = run_study(study=study, phases=phases, store=store, factory=StubFactory(protocol=study.protocol),
                            findings=[_near()] if name == "advised" else ())
        best[name] = archive.best().candidate_id
        if name == "advised":
            (report,) = finding_report(study=study, store=store)
            assert report.verdict == "outside" and report.best == 16
            assert [item["value"] for item in report.tried] == list(LAYERS)
    assert best["advised"] == best["grid"]


def test_the_report_counts_candidates_per_value(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    session = _started(study, store, [_near()])
    session.evaluate(candidate=_layer(2))
    (untested,) = finding_report(study=study, store=store)
    assert untested.verdict == "untested" and [item["value"] for item in untested.tried] == [2]
    session.evaluate(candidate=_layer(4))
    (report,) = finding_report(study=study, store=store)
    assert [(item["value"], item["candidates"], item["accepted"]) for item in report.tried] == [(2, 1, 1), (4, 1, 1)]
    assert report.best == 4 and report.verdict == "inside"
    assert "Tried: 2 (1 candidate, 1 accepted" in report.line() and "lies in what the finding advises" in report.line()


def test_advice_survives_the_store(tmp_path):
    (number,) = _advise(_template(_caa()), [_near()])
    modules = (["q_proj"], ["v_proj"], ["q_proj", "v_proj"])
    (verdict,) = _advise(_template(_sft(Choice(values=modules))), [_Modules()])
    for item in (number, verdict):
        restored = Advice.from_json(json.loads(dumps(item.to_json())))
        assert restored.line() == item.line() and restored.where() == item.where()
        assert restored.values == tuple(json.loads(json.dumps(list(item.values))))
