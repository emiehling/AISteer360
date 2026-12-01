"""Tests for the LoRA capacity finding and its arithmetic (`optimization/findings/lora_capacity.py`).

The article's numbers are compared after rounding to the digits the article prints, and the closed form is compared
with a direct simulation of its definition, the mean sum of the largest squared singular values of random matrices.
"""
import dataclasses
import math

import numpy as np
import pytest
from datasets import Dataset

from steerability.algorithms.core.fits import source_digest
from steerability.algorithms.structural_control.wrappers.trl.sfttrainer.args import SFTArgs
from steerability.optimization.findings import LoRACapacity
from steerability.optimization.findings.lora_capacity import (
    adapter_capacity,
    adapter_parameters,
    capacity,
    capacity_full,
    capacity_low_rank,
    rank_for,
)

DATASET = Dataset.from_dict({"text": ["a formal reply", "another formal reply"]})
TUTORIAL = [(896, 896, 24), (128, 896, 24)]
EVERY_LINEAR = [(896, 896, 48), (128, 896, 48), (4864, 896, 48), (896, 4864, 24)]


def _rounded(value: float, digits: int) -> float:
    """The value rounded to a number of significant digits."""
    return round(value, digits - 1 - math.floor(math.log10(abs(value))))


def _simulated(*, m: int, n: int, ranks: list[int], draws: int, seed: int = 0) -> dict[int, float]:
    """The capacity by its definition: the mean sum of the `r` largest squared singular values, over `2 ln 2`."""
    generator = np.random.default_rng(seed)
    totals = {rank: 0.0 for rank in ranks}
    for _ in range(draws):
        cumulative = np.cumsum(np.linalg.svd(generator.standard_normal((m, n)), compute_uv=False) ** 2)
        for rank in ranks:
            totals[rank] += float(cumulative[rank - 1])
    return {rank: total / draws / (2.0 * math.log(2.0)) for rank, total in totals.items()}


@pytest.mark.parametrize("label, reported, digits, value", [
    ("bits per LoRA parameter at low rank, 512 by 1024", 1.40, 3, capacity_low_rank(m=512, n=1024, r=1) / 1536),
    ("bits per LoRA parameter at low rank, 1024 by 3584", 1.32, 3, capacity_low_rank(m=1024, n=3584, r=1) / 4608),
    ("bits at full rank, 512 by 1024", 378_000, 3, capacity_full(m=512, n=1024)),
    ("bits per LoRA parameter at full rank, 512 by 1024", 0.48, 2, capacity_full(m=512, n=1024) / (512 * 1536)),
    ("LoRA parameters at rank 128, 512 by 1024", 197_000, 3, adapter_parameters(matrices=[(512, 1024, 1)], r=128)),
    ("bits per LoRA parameter at rank 128", 0.97, 2, capacity(m=512, n=1024, r=128) / (128 * 1536)),
    ("KB of the bits stored at rank 128", 23.9, 3, capacity(m=512, n=1024, r=128) / 8000),
    ("LoRA parameters, 72 matrices of 1024 by 3584 at rank 4", 1_330_000, 3,
     adapter_parameters(matrices=[(1024, 3584, 72)], r=4)),
    ("bits per LoRA parameter, the same adapter", 1.30, 3,
     adapter_capacity(matrices=[(1024, 3584, 72)], r=4) / adapter_parameters(matrices=[(1024, 3584, 72)], r=4)),
])
def test_the_articles_numbers(label, reported, digits, value):
    assert _rounded(value, digits) == pytest.approx(reported, rel=1e-9), label


def test_the_closed_form_agrees_with_a_simulation():
    ranks = [1, 4, 16, 64, 128, 256, 384, 512]
    simulated = _simulated(m=512, n=1024, ranks=ranks, draws=8)
    for rank in ranks:
        assert capacity(m=512, n=1024, r=rank) == pytest.approx(simulated[rank], rel=0.01), rank


def test_the_tutorials_adapter():
    assert round(adapter_capacity(matrices=TUTORIAL, r=1)) == 90_199
    assert round(adapter_capacity(matrices=TUTORIAL, r=8)) == 690_733
    assert round(adapter_capacity(matrices=TUTORIAL, r=32)) == 2_520_016
    assert round(rank_for(matrices=TUTORIAL, bits=40_000), 3) == 0.441
    assert round(rank_for(matrices=TUTORIAL, bits=1_888_000), 2) == 23.27


def test_an_adapter_on_every_linear_matrix():
    assert round(rank_for(matrices=EVERY_LINEAR, bits=1_888_000), 3) == 2.745
    assert round(adapter_capacity(matrices=EVERY_LINEAR, r=1)) == 693_241


def test_rank_for_searches_up_to_the_largest_full_rank():
    matrices = [(4, 4, 1), (64, 64, 1)]
    bits = adapter_capacity(matrices=matrices, r=10)
    assert bits > adapter_capacity(matrices=matrices, r=4)
    assert rank_for(matrices=matrices, bits=bits) == pytest.approx(10, rel=1e-6)
    assert rank_for(matrices=matrices, bits=adapter_capacity(matrices=matrices, r=64) + 1) == math.inf


def _arguments(**args):
    validated = SFTArgs(train_dataset=DATASET, use_peft=True, load_best_model_at_end=False, **args)
    return {item.name: getattr(validated, item.name) for item in dataclasses.fields(validated) if item.init}


@pytest.mark.parametrize("args", [
    {"use_peft": False},
    {"train_dataset": None},
    {"modules_to_save": ["lm_head"]},
    {"bias": "all"},
    {"training_args": {"chat_template_path": "Qwen/Qwen2.5-0.5B-Instruct"}},
])
def test_the_finding_declines_an_entry_it_does_not_cover(args):
    arguments = {**_arguments(), **args}
    assert LoRACapacity().needs(method="structural_control/sft", arguments=arguments) is None


def test_the_finding_needs_two_facts_that_every_rank_shares(tmp_path):
    template = tmp_path / "template.jinja"
    template.write_text("{{ messages }}")
    finding = LoRACapacity()
    eight = finding.needs(method="structural_control/sft", arguments=_arguments(r=8))
    thirty_two = finding.needs(method="structural_control/sft", arguments=_arguments(r=32))
    assert set(eight) == {"data", "shapes"}
    assert {name: source_digest(source) for name, source in eight.items()} == {
        name: source_digest(source) for name, source in thirty_two.items()
    }
    with_template = _arguments(training_args={"chat_template_path": str(template)})
    assert finding.needs(method="structural_control/sft", arguments=with_template) is not None


def _data(bits, *, sampled=10, examples=10, measured=True):
    if not measured:
        return {"measured": False, "reason": "the configuration packs examples or is padding-free"}
    return {"measured": True, "bits": bits, "standard_error": 120.0, "tokens": 400, "examples": examples,
            "sampled": sampled}


def _shapes(matrices=TUTORIAL, other=0):
    return {"matrices": [list(item) for item in matrices], "other": other}


def test_the_statement_points_to_the_rank_that_holds_the_data():
    (statement,) = LoRACapacity().advise(arguments=_arguments(), facts={"data": _data(40_000.0), "shapes": _shapes()})
    assert statement.argument == "r" and statement.log
    assert round(statement.value, 3) == 0.441
    assert (statement.low, statement.high) == pytest.approx((statement.value / 2, statement.value * 2))
    assert statement.numbers == pytest.approx({"data_bits": 40_000.0, "bits_per_rank": 90_199.0, "matrices": 48},
                                              rel=1e-5)
    assert statement.because.format(**statement.numbers) == (
        "The training data is 40,000 bits under the base model, and the adapter holds 90,199 bits per unit of rank on "
        "its 48 matrices."
    )
    (sampled,) = LoRACapacity().advise(arguments=_arguments(),
                                       facts={"data": _data(40_000.0, sampled=5), "shapes": _shapes()})
    assert sampled.numbers["sampled"] == 5 and "measured on 5 of 10 examples" in sampled.because.format(
        **sampled.numbers)


def test_an_adapter_that_cannot_hold_the_data_points_to_its_full_rank():
    bits = adapter_capacity(matrices=TUTORIAL, r=896) * 2
    (statement,) = LoRACapacity().advise(arguments=_arguments(), facts={"data": _data(bits), "shapes": _shapes()})
    assert (statement.value, statement.low, statement.high) == (896.0, 448.0, 896.0)
    assert "cannot hold the data" in statement.because


@pytest.mark.parametrize("data, shapes", [
    (_data(0.0, measured=False), _shapes()),
    (_data(0.0), _shapes()),
    (_data(40_000.0), _shapes(other=2)),
    (_data(40_000.0), _shapes(matrices=[])),
])
def test_no_statement_without_measured_data_or_linear_matrices(data, shapes, caplog):
    with caplog.at_level("INFO", logger="steerability.optimization.findings.lora_capacity"):
        assert LoRACapacity().advise(arguments=_arguments(), facts={"data": data, "shapes": shapes}) == []
    assert "lora-capacity gives no statement" in caplog.text
