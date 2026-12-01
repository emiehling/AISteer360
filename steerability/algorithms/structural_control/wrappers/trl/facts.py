"""Fit sources that measure what a TRL training entry would train on and train, without training.

`DataBits` is the size in bits of an entry's training data under the base model, over the tokens the entry's loss
covers (`SFTTrainerMixin.data_bits`). `AdapterShapes` is the shapes of the weight matrices that the entry's LoRA
adapter changes (`TRLMixin.adapter_shapes`). Both build the entry's control from its method key and its arguments,
and both are resolved through the fit cache like any fit source (`resolve_source`), so a value is measured once per
store. Their identities give the installed TRL or PEFT version, since what TRL's loss covers and what PEFT adapts
depend on them.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from steerability.algorithms.core.execution.access import ModelAccess


def _control(*, method: str, arguments: Mapping[str, Any]) -> Any:
    from steerability.algorithms.core.registry import resolve_method_key

    return resolve_method_key(method).control_cls(**dict(arguments))


@dataclass
class DataBits:
    """The size in bits of an entry's training data under the base model (`SFTTrainerMixin.data_bits`).

    Attributes:
        method: The entry's method key, e.g., `"structural_control/sft"`.
        arguments: The entry's arguments, with their defaults filled in.
        max_examples: The largest number of examples to measure, or None for every example.
        seed: The seed of the sample, which enters the identity only when `max_examples` is set.
    """

    method: str
    arguments: Mapping[str, Any]
    max_examples: int | None = None
    seed: int = 0
    access: ClassVar[ModelAccess] = ModelAccess.MODULE

    def fit_ingredients(self) -> dict[str, Any]:
        """The data identity of the entry (`data_identity`), the sample, and the TRL version."""
        import trl

        control = _control(method=self.method, arguments=self.arguments)
        return {
            "data": control.data_identity(),
            "max_examples": self.max_examples,
            "seed": None if self.max_examples is None else self.seed,
            "trl": trl.__version__,
        }

    def resolve(self, model, tokenizer, *, session=None) -> dict[str, Any]:
        """Measure the entry's training data on `model` (`data_bits`)."""
        control = _control(method=self.method, arguments=self.arguments)
        return control.data_bits(model, tokenizer, max_examples=self.max_examples, seed=self.seed)


@dataclass
class AdapterShapes:
    """The weight matrices that an entry's LoRA adapter changes on the base model (`TRLMixin.adapter_shapes`).

    The shapes are those of the adapted base layers, so the rank is not part of the identity.

    Attributes:
        method: The entry's method key, e.g., `"structural_control/sft"`.
        arguments: The entry's arguments, with their defaults filled in.
    """

    method: str
    arguments: Mapping[str, Any]
    access: ClassVar[ModelAccess] = ModelAccess.MODULE

    def fit_ingredients(self) -> dict[str, Any]:
        """The entry's `target_modules` and the PEFT version."""
        import peft

        return {"target_modules": self.arguments["target_modules"], "peft": peft.__version__}

    def resolve(self, model, tokenizer, *, session=None) -> dict[str, Any]:
        """Read the shapes of the adapted matrices on `model` (`adapter_shapes`)."""
        return _control(method=self.method, arguments=self.arguments).adapter_shapes(model)


__all__ = ["AdapterShapes", "DataBits"]
