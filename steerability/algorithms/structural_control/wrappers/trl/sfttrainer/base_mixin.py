import math
import random
import shutil
import tempfile
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from transformers import DataCollatorForLanguageModeling, PreTrainedModel, PreTrainedTokenizerBase
from trl import SFTConfig, SFTTrainer

from steerability.algorithms.structural_control.base import StructuralControl
from steerability.algorithms.structural_control.wrappers.trl.base_mixin import (
    TRLMixin,
    materialized_dataset,
    resolve_config_kwargs,
)

# the arguments that do not change which tokens the loss of a training covers, left out of `data_identity`
LOSS_TOKEN_INDEPENDENT = frozenset({
    "eval_dataset", "learning_rate", "num_train_epochs", "per_device_train_batch_size", "per_device_eval_batch_size",
    "gradient_accumulation_steps", "warmup_steps", "save_strategy", "load_best_model_at_end", "logging_steps",
    "report_to", "use_peft", "peft_type", "r", "lora_alpha", "target_modules", "modules_to_save", "lora_dropout",
    "bias", "task_type", "init_lora_weights", "use_rslora", "adapter_name", "merge_lora_after_train",
})

# the training arguments of a measurement, which act on nothing outside the process and change no loss token
MEASUREMENT_OVERRIDES = {
    "push_to_hub": False,
    "report_to": "none",
    "save_strategy": "no",
    "eval_strategy": "no",
    "load_best_model_at_end": False,
    "dataloader_drop_last": False,
    "full_determinism": False,
}

MODEL_INPUTS = frozenset({"input_ids", "attention_mask", "labels"})
POSITIONS_PER_CHUNK = 512  # the positions whose logits are taken to float32 together


def _random_states() -> dict[str, Any]:
    """The states of the global random generators that building a trainer seeds."""
    import numpy

    states = {"python": random.getstate(), "numpy": numpy.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_random_states(states: Mapping[str, Any]) -> None:
    import numpy

    random.setstate(states["python"])
    numpy.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states:
        torch.cuda.set_rng_state_all(states["cuda"])


def _row_bits(*, model: Any, input_ids: torch.Tensor, labels: torch.Tensor) -> tuple[float, int]:
    """The code length in bits of one unpadded row's loss tokens under `model`, and the number of those tokens."""
    # the logits at position t - 1 predict the label at position t
    logits = model(input_ids=input_ids.unsqueeze(0)).logits[0, :-1]
    targets = labels[1:]
    total = 0.0
    for start in range(0, targets.shape[0], POSITIONS_PER_CHUNK):
        part = targets[start:start + POSITIONS_PER_CHUNK]
        if not bool((part != -100).any()):
            continue
        chunk = logits[start:start + POSITIONS_PER_CHUNK].float()
        total += float(F.cross_entropy(chunk, part, ignore_index=-100, reduction="sum"))
    return total / math.log(2.0), int((targets != -100).sum())


class SFTTrainerMixin(TRLMixin, StructuralControl):
    """
    SFT structural control (backed by TRL's SFTTrainer).
    """

    # filled by Args dataclass
    train_dataset: Any | None = None
    eval_dataset: Any | None = None
    data_collator: Any | None = None

    def _trainer(
        self,
        *,
        model: PreTrainedModel,
        train_dataset: Any,
        eval_dataset: Any,
        peft_config: Any,
        overrides: Mapping[str, Any] | None = None,
    ) -> SFTTrainer:
        """The `SFTTrainer` of this configuration, with `overrides` applied to its training arguments.

        The training arguments are the configured ones with the resolved output directory, and an `output_dir` in
        `overrides` replaces it without creating the control's own directory. The collator is the configured one, or
        a language-modeling collator for a tokenized dataset without labels.

        Args:
            model: The resolved model.
            train_dataset: The training dataset, loaded.
            eval_dataset: The evaluation dataset, loaded, or None.
            peft_config: The adapter configuration, or None.
            overrides: Training arguments that replace the configured ones, or None.

        Returns:
            The trainer.
        """
        overrides = dict(overrides or {})
        base = self.training_args if "output_dir" in overrides else self._config_kwargs(self.training_args)
        training_config = SFTConfig(**resolve_config_kwargs(SFTConfig, {**base, **overrides}))
        data_collator = self.data_collator
        if data_collator is None and train_dataset is not None and hasattr(train_dataset, "features"):
            if "labels" not in train_dataset.features and "input_ids" in train_dataset.features:
                data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False)
        return SFTTrainer(
            model=model,
            args=training_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            processing_class=self.tokenizer,
            peft_config=peft_config,
        )

    def _train(
        self,
        model: PreTrainedModel | None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        **_,
    ) -> PreTrainedModel:

        self.tokenizer = tokenizer or (getattr(model, "tokenizer", None) if model is not None else None)

        # resolve or load as needed
        model, self.tokenizer = self._resolve_model_tokenizer(model, self.tokenizer)

        # a dataset given by reference loads here; the configured arguments stay as the caller gave them
        train_dataset = materialized_dataset(dataset=self.train_dataset)
        eval_dataset = materialized_dataset(dataset=self.eval_dataset)

        # train if a dataset is provided
        if train_dataset is not None:
            trainer = self._trainer(
                model=model,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                peft_config=self._peft_config(model),
            )
            trainer.train(resume_from_checkpoint=self.training_args.get("resume_from_checkpoint"))
            model = trainer.model
            self._maybe_save_trained_artifacts(trainer)

            # optional in-place LoRA merge, then re-freeze
            model = self._maybe_merge_lora_in_place(model)

        return self._post_train_freeze(model)

    def data_identity(self) -> Any | None:
        """The arguments that decide which tokens the loss covers, or None when nothing trains.

        The identity is `fit_identity()` without the arguments that do not change the loss tokens (the optimizer,
        schedule, batch sizes, logging, the evaluation dataset, and the adapter's configuration), removed at the top
        level and inside `training_args`. Every other argument stays, including a data option of a later TRL
        release, so two configurations with equal identities cover the same tokens.

        Returns:
            The identity, or None.
        """
        identity = self.fit_identity()
        if identity is None:
            return None
        payload = {key: value for key, value in identity.items() if key not in LOSS_TOKEN_INDEPENDENT}
        if isinstance(payload.get("training_args"), dict):
            payload["training_args"] = {
                key: value for key, value in payload["training_args"].items() if key not in LOSS_TOKEN_INDEPENDENT
            }
        return payload

    def data_bits(
        self,
        model: PreTrainedModel | None,
        tokenizer: PreTrainedTokenizerBase | None = None,
        *,
        max_examples: int | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """The code length of the training data under `model`, over the tokens this configuration's loss covers.

        The code length is minus the sum of `log2 p(token | prefix)` over the tokens whose label is not -100 in the
        batches of the trainer this configuration trains with, i.e., the loss of the training at its start, in bits.
        The trainer is built with the configured data arguments and with the training arguments of
        `MEASUREMENT_OVERRIDES` and a temporary output directory, which is removed afterwards. Each prepared example is
        visited once, in order, through the trainer's evaluation loader, and its loss is computed on its unpadded row
        without gradients. Building the trainer seeds the global random generators, and their states (Python, NumPy,
        torch, and CUDA) are restored afterwards. The model's weights are not changed, and its training mode and
        `forward` are restored.

        With `max_examples` below the number of examples, a sample of that many examples is measured (drawn with
        `random.Random(seed)`, in dataset order), and the bits are scaled to the whole dataset. An example that the
        trainer drops (one that truncation leaves without a loss token) counts as zero bits.

        Args:
            model: The base model, or None to load it from `base_model_name_or_path`.
            tokenizer: The tokenizer, or None.
            max_examples: The largest number of examples to measure, or None for every example.
            seed: The seed of the sample.

        Returns:
            `{"measured": True, "bits", "standard_error", "tokens", "examples", "sampled"}`, where `standard_error`
            is that of the scaled sum (0.0 when every example was measured) and `tokens` counts the loss tokens of the
            measured examples. When the data cannot be measured this way, `{"measured": False, "reason": ...}`: for a
            dataset without a length, a configuration that packs examples or is padding-free, and a batch without
            `labels` or `attention_mask` or with another model input.

        Raises:
            ValueError: If `max_examples` is below 2.
        """
        if max_examples is not None and (isinstance(max_examples, bool) or max_examples < 2):
            raise ValueError(f"max_examples must be at least 2 or None; got {max_examples!r}.")
        self.tokenizer = tokenizer or (getattr(model, "tokenizer", None) if model is not None else None)
        model, self.tokenizer = self._resolve_model_tokenizer(model, self.tokenizer)
        dataset = materialized_dataset(dataset=self.train_dataset)
        try:
            examples = len(dataset)
        except TypeError:
            return {"measured": False, "reason": "the training dataset has no length (an iterable dataset)"}
        sampled = examples
        if max_examples is not None and max_examples < examples:
            dataset = dataset.select(sorted(random.Random(seed).sample(range(examples), max_examples)))
            sampled = max_examples
        states = _random_states()
        directory = tempfile.mkdtemp(prefix="steerability-data-bits-")
        own_forward = model.__dict__.get("forward")
        training = model.training
        try:
            trainer = self._trainer(
                model=model,
                train_dataset=dataset,
                eval_dataset=None,
                peft_config=None,
                overrides={**MEASUREMENT_OVERRIDES, "output_dir": directory},
            )
            if getattr(trainer.args, "packing", False) or getattr(trainer, "padding_free", False):
                return {"measured": False, "reason": "the configuration packs examples or is padding-free"}
            measured, tokens = self._measure(trainer=trainer)
        finally:
            if own_forward is None:
                model.__dict__.pop("forward", None)
            else:
                model.forward = own_forward
            model.train(training)
            _restore_random_states(states)
            shutil.rmtree(directory, ignore_errors=True)
        if isinstance(measured, str):
            return {"measured": False, "reason": measured}
        values = measured + [0.0] * max(0, sampled - len(measured))
        standard_error = 0.0
        if sampled < examples:
            mean = sum(values) / sampled
            deviation = math.sqrt(sum((value - mean) ** 2 for value in values) / (sampled - 1))
            standard_error = examples * deviation / math.sqrt(sampled) * math.sqrt(1 - sampled / examples)
        return {
            "measured": True,
            "bits": sum(values) * examples / sampled,
            "standard_error": standard_error,
            "tokens": tokens,
            "examples": examples,
            "sampled": sampled,
        }

    @staticmethod
    def _measure(*, trainer: SFTTrainer) -> tuple[list[float] | str, int]:
        """The bits of each prepared example and the number of loss tokens, or a reason the batches cannot be read."""
        model = trainer.model
        device = next(model.parameters()).device
        model.eval()
        bits: list[float] = []
        tokens = 0
        with torch.no_grad():
            for batch in trainer.get_eval_dataloader(trainer.train_dataset):
                keys = set(batch)
                if not {"labels", "attention_mask"} <= keys or keys - MODEL_INPUTS:
                    return f"a batch of the trainer has the keys {sorted(keys)}", 0
                for row in range(batch["input_ids"].shape[0]):
                    mask = batch["attention_mask"][row].bool()
                    row_bits, row_tokens = _row_bits(
                        model=model,
                        input_ids=batch["input_ids"][row][mask].to(device),
                        labels=batch["labels"][row][mask].to(device),
                    )
                    bits.append(row_bits)
                    tokens += row_tokens
        return bits, tokens
