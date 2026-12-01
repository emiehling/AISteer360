"""Tests for the record of a study's data (`optimization/resources.py`)."""
import copy

import pytest

pytest.importorskip("inspect_ai")

from steerability.algorithms.core.recipe import Choice, Interval, entry
from steerability.algorithms.core.store import Store
from steerability.algorithms.input_control.system_prompt.control import SystemPrompt
from steerability.algorithms.state_control.caa.control import CAA
from steerability.optimization import Resource, Resources, check_resources, optional, split_items, structures
from steerability.optimization.measurement.pools import check_pools
from steerability.optimization.study import Constraint, Study
from tests.optimization.helpers import OTHER, PAIRS, RAW, Truth, benchmarks, protocol


def _quiet(recipe, item_id):
    return Truth()


def _caa(data):
    return entry(CAA, data=data, train_spec=RAW, layer_id=1, multiplier=Interval(0.0, 3.0))


def _space(data):
    return structures(optional(_caa(data)), optional(entry(SystemPrompt, name="prompt", text="be formal")))


def _record(capability_id="capability-id", behavior_id="behavior-id"):
    pairs, other = dict(PAIRS), dict(OTHER)
    return Resources(items={
        "pairs": Resource(value=pairs, drawn_from={capability_id: ["c-1", "c-2"], behavior_id: ["b-1"]}),
        "other": Resource(value=other, drawn_from={capability_id: ["c-2", "c-3"]}),
        "text": Resource(value=["a formal reply"]),
    })


def test_fit_item_ids_are_the_union_over_the_resources():
    resources = _record()
    assert resources.fit_item_ids() == {
        "capability-id": frozenset({"c-1", "c-2", "c-3"}),
        "behavior-id": frozenset({"b-1"}),
    }
    assert Resources(items={"text": Resource(value="text")}).fit_item_ids() == {}


def test_a_value_is_returned_as_the_same_object():
    resources = _record()
    assert resources.value(name="pairs") is resources.items["pairs"].value
    with pytest.raises(KeyError, match="its resources are \\['other', 'pairs', 'text'\\]"):
        resources.value(name="missing")
    with pytest.raises(TypeError, match="must be a Resource"):
        Resources(items={"pairs": PAIRS})


def test_a_data_argument_that_is_no_resource_is_reported():
    resources = _record()
    assert check_resources(space=_space(dict(PAIRS)), resources=resources) == {"caa": ("caa.data",),
                                                                             "prompt+caa": ("caa.data",)}
    chosen = {"caa": structures(optional(_caa(Choice(values=(resources.value(name="pairs"), dict(OTHER))))))["caa"]}
    assert check_resources(space=chosen, resources=resources) == {"caa": ("caa.data",)}


def test_an_equal_copy_is_not_known():
    resources = _record()
    copied = copy.deepcopy(resources.value(name="pairs"))
    assert copied == resources.value(name="pairs")
    assert check_resources(space={"caa": structures(optional(_caa(copied)))["caa"]}, resources=resources) == {
        "caa": ("caa.data",),
    }


def test_a_space_built_from_the_record_has_nothing_to_report():
    resources = _record()
    both = Choice(values=(resources.value(name="pairs"), resources.value(name="other")))
    assert check_resources(space=_space(resources.value(name="pairs")), resources=resources) == {}
    assert check_resources(space={"caa": structures(optional(_caa(both)))["caa"]}, resources=resources) == {}


def test_a_study_built_from_the_record_validates(tmp_path):
    store = Store.open(root=tmp_path / "store")
    capability, behavior = benchmarks(_quiet)
    for benchmark in (capability, behavior):
        benchmark.prepare(store)
    drawn = {capability.id: ["capability-00003", "capability-00007"], behavior.id: ["behavior-00011"]}
    resources = Resources(items={"pairs": Resource(value=dict(PAIRS), drawn_from=drawn)})
    fit_items = resources.fit_item_ids()
    pools = {
        benchmark.id: split_items(benchmark, held_out=held_out, seed=0, exclude=fit_items.get(benchmark.id, ()))
        for benchmark, held_out in ((capability, 2000), (behavior, 200))
    }
    space = _space(resources.value(name="pairs"))
    assert check_resources(space=space, resources=resources) == {}

    def study_with(fit_item_ids):
        return Study(
            name="synthetic",
            protocol=protocol(),
            space=space,
            objective=behavior,
            constraints=(Constraint(benchmark=capability, margin=0.05),),
            pools=pools,
            fit_item_ids=fit_item_ids,
        )

    study = study_with(fit_items)
    check_pools(study)
    by_hand = study_with({capability.id: {"capability-00003", "capability-00007"}, behavior.id: {"behavior-00011"}})
    assert by_hand.id == study.id
