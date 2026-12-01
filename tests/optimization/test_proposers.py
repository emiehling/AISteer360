"""Tests for the built-in proposers (`search/proposers/`)."""
import logging

import pytest

pytest.importorskip("inspect_ai")

from datasets import Dataset

from steerability.algorithms.core.recipe import Choice, Template, Text, entry
from steerability.algorithms.core.store import Store
from steerability.algorithms.input_control.system_prompt.control import SystemPrompt
from steerability.algorithms.structural_control.wrappers.trl.sfttrainer.control import SFT
from steerability.optimization import optional, structures
from steerability.optimization.evaluation.archive import ArchiveEntry, ArchiveView
from steerability.optimization.evaluation.session import StudySession
from steerability.optimization.findings import Statement
from steerability.optimization.search.loop import SearchPhase, run_study
from steerability.optimization.search.proposers import AdvisedProposer, GridProposer, RandomProposer
from steerability.optimization.study import Candidate
from tests.optimization.helpers import (
    FixedFinding,
    StubFactory,
    Truth,
    argument,
    build_study,
    caa_template,
    multiplier,
    prompt_template,
)

TEXTS = tuple(f"text {index}" for index in range(6))


def _truth(recipe, item_id):
    value = multiplier(recipe)
    if value is not None:
        return Truth(loss=0.0055 * value * value, gain=0.05 * value)
    text = argument(recipe, "input_control/system_prompt", "text")
    return Truth(loss=0.01 * TEXTS.index(text), gain=0.02 + 0.02 * TEXTS.index(text))


def _session(store, **kwargs):
    study = build_study(store, _truth, **kwargs)
    session = StudySession(study, store=store, factory=StubFactory(study.protocol))
    session.start()
    return session


@pytest.fixture()
def space():
    return {"caa": caa_template(), "prompt": prompt_template(TEXTS)}


def test_grid_and_random_proposers(tmp_path, space):
    session = _session(Store.open(tmp_path / "store"), space=space)
    grid = GridProposer(session.study)
    first = grid.ask(session.archive.view(), 3)
    assert first == [Candidate("caa", {}), Candidate("prompt", {"prompt.text": "text 0"}),
                     Candidate("prompt", {"prompt.text": "text 1"})]
    assert len(grid.ask(session.archive.view(), 10)) == 4
    assert grid.ask(session.archive.view(), 10) == []
    draws = RandomProposer(session.study, seed=3).ask(session.archive.view(), 5)
    assert draws == RandomProposer(session.study, seed=3).ask(session.archive.view(), 5)
    assert len({session.study.candidate_id(candidate) for candidate in draws}) == len(draws)
    session.evaluate(draws[0])
    assert session.study.candidate_id(draws[0]) not in {
        session.study.candidate_id(candidate) for candidate in RandomProposer(session.study, seed=3).ask(
            session.archive.view(), 5)
    }


def test_the_grid_requires_discrete_proposer_axes(tmp_path):
    session = _session(Store.open(tmp_path / "store"), space={"caa": caa_template()}, searched={"caa.multiplier"})
    with pytest.raises(ValueError, match="continuous"):
        GridProposer(session.study)


def test_the_random_proposer_warns_about_text_axes(tmp_path, space, caplog):
    text_space = {"caa": caa_template(), "text": Template((entry(SystemPrompt, text=Text(max_chars=200)),))}
    with_text = build_study(Store.open(tmp_path / "text"), _truth, space=text_space)
    with caplog.at_level(logging.WARNING, logger="steerability.optimization.search.proposers.random"):
        RandomProposer(with_text, seed=0)
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1 and "'text'" in warnings[0] and "system_prompt.text" in warnings[0]
    caplog.clear()
    without_text = build_study(Store.open(tmp_path / "plain"), _truth, space=space)
    with caplog.at_level(logging.WARNING, logger="steerability.optimization.search.proposers.random"):
        RandomProposer(without_text, seed=0)
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


def test_structures_restrict_the_grid_and_the_random_proposer(tmp_path, space):
    text_space = {**space, "text": Template(entries=(entry(SystemPrompt, name="free", text=Text(max_chars=200)),))}
    study = build_study(store=Store.open(root=tmp_path / "store"), truth=_truth, space=text_space)
    empty = ArchiveView(entries=())
    with pytest.raises(ValueError, match="Text range"):
        GridProposer(study=study)
    grid = GridProposer(study=study, structures=["prompt", "caa"])
    assert [candidate.structure for candidate in grid.ask(view=empty, n=100)] == ["caa"] + ["prompt"] * len(TEXTS)
    draws = RandomProposer(study=study, seed=0, structures=["prompt"]).ask(view=empty, n=4)
    assert len(draws) == 4 and {candidate.structure for candidate in draws} == {"prompt"}
    with pytest.raises(ValueError, match="not in the study"):
        GridProposer(study=study, structures=["missing"])
    with pytest.raises(ValueError, match="empty"):
        RandomProposer(study=study, seed=0, structures=[])


LAYERS = (1, 2, 4, 8, 16)
NEAR = Statement(argument="layer_id", value=2.745, low=1.37, high=5.49, log=True)


def _layers(recipe, item_id):
    layer = argument(recipe, "state_control/caa", "layer_id")
    return Truth(gain=0.05 if layer is None else 0.05 + 0.02 * LAYERS.index(layer))


def _layer_study(store, space=None):
    space = space if space is not None else {"caa": caa_template(layer_id=Choice(values=LAYERS))}
    return build_study(store, _layers, space=space)


def _layers_of(candidates):
    return [candidate.values["caa.layer_id"] for candidate in candidates]


def test_the_advised_proposer_proposes_the_preferred_value_then_the_others_in_the_range_and_nothing_else(tmp_path):
    store = Store.open(tmp_path / "store")
    study = _layer_study(store)
    finding = FixedFinding(NEAR)
    proposer = AdvisedProposer(study=study)
    view = ArchiveView(entries=(), findings=(finding,))
    assert _layers_of(proposer.ask(view=view, n=10)) == [2, 4]
    assert proposer.ask(view=view, n=10) == []
    archive = run_study(study=study, phases=[SearchPhase(engine=AdvisedProposer(study=study))], store=store,
                        factory=StubFactory(study.protocol), findings=[finding])
    assert sorted(entry.values["caa.layer_id"] for entry in archive.view()) == [2, 4]


def _sft_study(store):
    data = Dataset.from_dict({"text": ["a formal reply", "another formal reply"]})
    sft = entry(SFT, name="sft", train_dataset=data, use_peft=True, r=Choice(values=LAYERS))
    prompt = entry(SystemPrompt, name="prompt", text=Choice(values=("be formal", "be brief")))
    return build_study(store, _layers, space=structures(optional(sft), optional(prompt)))


def test_the_advised_proposer_takes_trained_values_only_when_fits_are_closed(tmp_path):
    study = _sft_study(Store.open(tmp_path / "store"))
    finding = FixedFinding(Statement(argument="r", value=2.745, low=1.37, high=5.49, log=True),
                           methods=("structural_control/sft",))
    trained = ArchiveEntry(
        candidate_id=study.candidate_id(candidate=Candidate(structure="sft", values={"sft.r": 4})),
        structure="sft", values={"sft.r": 4}, status="accepted", stage=5, reason=None, fitness=0.1, summary={},
    )
    proposer = AdvisedProposer(study=study, structures=["sft+prompt"])
    closed = ArchiveView(entries=(trained,), fits_open=False, findings=(finding,))
    assert proposer.ask(view=closed, n=10) == [
        Candidate(structure="sft+prompt", values={"sft.r": 4, "prompt.text": "be formal"}),
    ]
    opened = AdvisedProposer(study=study, structures=["sft+prompt"])
    assert [candidate.values["sft.r"] for candidate in opened.ask(
        view=ArchiveView(entries=(trained,), findings=(finding,)), n=10,
    )] == [2, 4]


def test_a_second_process_on_the_store_proposes_nothing(tmp_path):
    store = Store.open(tmp_path / "store")
    study = _layer_study(store)
    finding = FixedFinding(NEAR)
    run_study(study=study, phases=[SearchPhase(engine=AdvisedProposer(study=study))], store=store,
              factory=StubFactory(study.protocol), findings=[finding])
    session = StudySession(study, store=store, factory=StubFactory(study.protocol), findings=[finding])
    session.start()
    assert AdvisedProposer(study=study).ask(view=session.view(), n=10) == []


def test_a_structure_without_an_advised_path_gets_no_candidate(tmp_path):
    study = _layer_study(Store.open(tmp_path / "store"), space={"prompt": prompt_template(TEXTS)})
    view = ArchiveView(entries=(), findings=(FixedFinding(NEAR),))
    assert AdvisedProposer(study=study).ask(view=view, n=10) == []
