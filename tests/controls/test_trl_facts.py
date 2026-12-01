"""Tests for the facts of a TRL training entry: the size of its data and the shapes of its adapter.

The model is the tiny in-process Llama of `tests/utils/tiny_models.py` with its WordLevel tokenizer, and every
trainer runs on the CPU (`SFTTrainerMixin.data_bits`, `TRLMixin.adapter_shapes`, `wrappers/trl/facts.py`).
"""
import math
import random
import tempfile
from pathlib import Path

import numpy
import pytest
import torch
from datasets import Dataset

from steerability.algorithms.core.identity import content_id
from steerability.algorithms.structural_control.wrappers.trl.sfttrainer import SFT
from tests.utils.tiny_models import tiny_llama, wordlevel_tokenizer

CPU = {"use_cpu": True, "bf16": False, "fp16": False}
TEXTS = ["the cat sat on the mat", "the dog ran fast", "the cat ran", "a dog sat on the mat fast", "the mat",
         "the dog sat on the cat"]


@pytest.fixture()
def model():
    torch.manual_seed(0)
    return tiny_llama(num_layers=2, hidden=16, heads=2, vocab=16)


@pytest.fixture()
def tokenizer():
    return wordlevel_tokenizer()


def _sft(train_dataset, *, training_args=None, **args):
    return SFT(
        train_dataset=train_dataset,
        use_peft=args.pop("use_peft", True),
        r=args.pop("r", 4),
        target_modules=args.pop("target_modules", ["q_proj", "v_proj"]),
        load_best_model_at_end=False,
        report_to="none",
        training_args={**CPU, **(training_args or {})},
        **args,
    )


def _tokenized(tokenizer, texts, *, masked_prefix=0):
    encoded = tokenizer(list(texts))["input_ids"]
    labels = [[-100] * masked_prefix + list(ids[masked_prefix:]) for ids in encoded]
    return Dataset.from_dict({"input_ids": encoded, "labels": labels})


def _by_hand(model, dataset):
    bits, tokens = 0.0, 0
    with torch.no_grad():
        for ids, labels in zip(dataset["input_ids"], dataset["labels"]):
            log_probs = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits[0].float(), dim=-1)
            for position in range(1, len(ids)):
                if labels[position] != -100:
                    bits -= float(log_probs[position - 1, labels[position]]) / math.log(2.0)
                    tokens += 1
    return bits, tokens


def test_data_bits_equal_the_loss_summed_by_hand(model, tokenizer):
    for masked_prefix in (0, 2):
        dataset = _tokenized(tokenizer, TEXTS[:2], masked_prefix=masked_prefix)
        expected_bits, expected_tokens = _by_hand(model, dataset)
        measured = _sft(dataset).data_bits(model, tokenizer)
        assert measured["measured"] and (measured["examples"], measured["sampled"]) == (2, 2)
        assert measured["tokens"] == expected_tokens
        assert measured["bits"] == pytest.approx(expected_bits, rel=1e-5)
        assert measured["standard_error"] == 0.0


def _eval_loss(control, model, dataset, directory):
    trainer = control._trainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=dataset,
        peft_config=None,
        overrides={"output_dir": str(directory), "per_device_eval_batch_size": len(dataset), "report_to": "none",
                   "eval_strategy": "no", "save_strategy": "no"},
    )
    return trainer.evaluate()["eval_loss"]


@pytest.mark.parametrize("dataset", [
    Dataset.from_dict({"text": TEXTS[:3]}),
    Dataset.from_dict({"prompt": ["the cat", "the dog"], "completion": [" sat on the mat", " ran fast"]}),
])
def test_data_bits_agree_with_the_trainers_own_loss(model, tokenizer, dataset, tmp_path):
    control = _sft(dataset)
    measured = control.data_bits(model, tokenizer)
    loss = _eval_loss(control, model, dataset, tmp_path / "eval")
    assert measured["bits"] == pytest.approx(loss * measured["tokens"] / math.log(2.0), rel=1e-3)


def test_a_completion_only_loss_counts_fewer_tokens_than_the_whole_text(model, tokenizer):
    dataset = Dataset.from_dict({"prompt": ["the cat", "the dog"], "completion": [" sat on the mat", " ran fast"]})
    completion = _sft(dataset).data_bits(model, tokenizer)
    whole = _sft(dataset, training_args={"completion_only_loss": False}).data_bits(model, tokenizer)
    assert 0 < completion["tokens"] < whole["tokens"] and completion["bits"] < whole["bits"]


def test_a_sample_is_scaled_and_reports_a_standard_error(model, tokenizer):
    dataset = _tokenized(tokenizer, TEXTS)
    sampled = _sft(dataset).data_bits(model, tokenizer, max_examples=3, seed=1)
    assert (sampled["examples"], sampled["sampled"]) == (6, 3)
    chosen = sorted(random.Random(1).sample(range(6), 3))
    bits, tokens = _by_hand(model, dataset.select(chosen))
    assert sampled["bits"] == pytest.approx(bits * 2, rel=1e-5) and sampled["tokens"] == tokens
    assert sampled["standard_error"] > 0
    with pytest.raises(ValueError, match="max_examples"):
        _sft(dataset).data_bits(model, tokenizer, max_examples=1)


def test_packing_and_an_iterable_dataset_are_not_measured(model, tokenizer):
    dataset = Dataset.from_dict({"text": TEXTS[:3]})
    packed = _sft(dataset, training_args={"packing": True}).data_bits(model, tokenizer)
    assert packed["measured"] is False and "packs" in packed["reason"]
    iterable = _sft(dataset.to_iterable_dataset()).data_bits(model, tokenizer)
    assert iterable["measured"] is False and "no length" in iterable["reason"]


def test_data_bits_leave_the_weights_and_no_directory_behind(model, tokenizer, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    _sft(_tokenized(tokenizer, TEXTS[:2])).data_bits(model, tokenizer)
    after = model.state_dict()
    assert set(after) == set(before) and all(torch.equal(before[name], after[name]) for name in before)
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith("steerability-")] == []
    assert "forward" not in model.__dict__ and not model.training


def _draws():
    return random.random(), float(numpy.random.random()), float(torch.rand(1))


def test_data_bits_leave_the_random_generators_as_they_were(model, tokenizer):
    control = _sft(_tokenized(tokenizer, TEXTS[:2]), seed=123)
    random.seed(7)
    numpy.random.seed(7)
    torch.manual_seed(7)
    control.data_bits(model, tokenizer)
    measured = _draws()
    random.seed(7)
    numpy.random.seed(7)
    torch.manual_seed(7)
    assert _draws() == measured


DATASET_TEXT = Dataset.from_dict({"text": TEXTS[:3]})


def _identity(**args):
    return content_id(_sft(args.pop("dataset", DATASET_TEXT), **args).data_identity())


def test_the_data_identity_ignores_the_rank_and_the_optimizer_and_follows_the_data():
    base = _identity()
    assert _identity(r=32) == base
    assert _identity(num_train_epochs=7) == base
    assert _identity(learning_rate=1e-3) == base
    assert _identity(max_length=16) != base
    assert _identity(dataset=Dataset.from_dict({"text": TEXTS[3:]})) != base
    assert _identity(training_args={"completion_only_loss": False}) != base


def _lora_modules(model):
    from peft.tuners.lora import LoraLayer

    return [name for name, module in model.named_modules() if isinstance(module, LoraLayer)]


def test_adapter_shapes_are_those_of_a_trained_adapter(model, tokenizer, tmp_path):
    from safetensors.torch import load_file

    torch.manual_seed(0)
    fresh = tiny_llama(num_layers=2, hidden=16, heads=2, vocab=16)
    control = _sft(_tokenized(tokenizer, TEXTS[:2]), output_dir=str(tmp_path / "out"),
                   training_args={"max_steps": 1}, target_modules=["q_proj", "v_proj", "o_proj"])
    shapes = control.adapter_shapes(fresh)
    control.steer(model, tokenizer=tokenizer)
    tensors = load_file(str(Path(tmp_path / "out") / "adapter_model.safetensors"))
    counts: dict[tuple[int, int], int] = {}
    for name, tensor in tensors.items():
        if "lora_A" in name:
            partner = tensors[name.replace("lora_A", "lora_B")]
            shape = (int(partner.shape[0]), int(tensor.shape[1]))
            counts[shape] = counts.get(shape, 0) + 1
    assert shapes == {"matrices": [[m, n, count] for (m, n), count in sorted(counts.items())], "other": 0}
    assert sum(count for _, _, count in shapes["matrices"]) == 6


def test_adapter_shapes_leave_the_model_without_an_adapter(model, tokenizer):
    keys = set(model.state_dict())
    flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    shapes = _sft(_tokenized(tokenizer, TEXTS[:2])).adapter_shapes(model)
    assert shapes["matrices"] and shapes["other"] == 0
    assert _lora_modules(model) == [] and not hasattr(model, "peft_config")
    assert set(model.state_dict()) == keys
    assert {name: parameter.requires_grad for name, parameter in model.named_parameters()} == flags
    assert _sft(_tokenized(tokenizer, TEXTS[:2]), use_peft=False).adapter_shapes(model) == {"matrices": [], "other": 0}
