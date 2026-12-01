"""The rank at which a LoRA adapter's capacity equals the size of its training data.

The capacity of a rank-`r` update of an `m` by `n` matrix is `E[s_1^2 + ... + s_r^2] / (2 ln 2)` bits, where `s_1`
to `s_r` are the largest singular values of an `m` by `n` matrix of standard normal entries. Its closed form is the
article's, from the Marchenko-Pastur limit (`capacity`). An adapter's capacity is the sum over the matrices it
changes, given as `(m, n, count)` (`adapter_capacity`). The finding (`LoRACapacity`) points the rank of an `SFT`
LoRA entry at the rank where that sum reaches the size of the training data in bits under the base model
(`rank_for`), with the facts `DataBits` and `AdapterShapes` of the TRL wrapper.

Reference:

    - "Predicting LoRA size for any dataset"
      Engram
      [https://engram.com/blog/lora-size](https://engram.com/blog/lora-size)
"""
from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from steerability.optimization.findings.contract import Statement

logger = logging.getLogger(__name__)

LN2 = math.log(2.0)
BISECTION_STEPS = 80

SENTENCE = (
    "The training data is {data_bits:,.0f} bits under the base model, and the adapter holds "
    "{bits_per_rank:,.0f} bits per unit of rank on its {matrices:.0f} matrices."
)
CANNOT_HOLD = (
    "The training data is {data_bits:,.0f} bits under the base model, more than the adapter holds at its full rank "
    "on its {matrices:.0f} matrices ({bits_per_rank:,.0f} bits per unit of rank), so the adapter cannot hold the data."
)
SAMPLED = (
    " The size was measured on {sampled:.0f} of {examples:.0f} examples, with a standard error of "
    "{standard_error:,.0f} bits."
)

Matrices = Sequence[tuple[int, int, int]]


def capacity_full(*, m: int, n: int) -> float:
    """The capacity of a full-rank update of an `m` by `n` matrix, `m * n / (2 ln 2)` bits."""
    return m * n / (2.0 * LN2)


def capacity_low_rank(*, m: int, n: int, r: float) -> float:
    """The capacity at a rank far below `min(m, n)`, `(sqrt(m) + sqrt(n))**2 / (2 ln 2) * r` bits."""
    return (math.sqrt(m) + math.sqrt(n)) ** 2 / (2.0 * LN2) * r


def _curve(*, m: int, n: int, phi: float) -> tuple[float, float]:
    """The point `(r, C(r))` of the article's parametric curve at `phi` in [0, pi], for `m <= n`."""
    gamma = m / n
    root = math.sqrt(gamma)
    turn = math.pi / 2 if phi >= math.pi else math.atan((1 - root) / (1 + root) * math.tan(phi / 2))
    rank = m * ((1 + gamma) * phi - 2 * root * math.sin(phi) - 2 * (1 - gamma) * turn) / (2 * math.pi * gamma)
    bits = capacity_full(m=m, n=n) * (phi - math.sin(phi) * math.cos(phi)) / math.pi
    return rank, bits


def capacity(*, m: int, n: int, r: float) -> float:
    """The capacity of a rank-`r` update of an `m` by `n` matrix, from the closed form of the Marchenko-Pastur limit.

    Args:
        m: One dimension of the matrix.
        n: The other dimension.
        r: The rank, from 0 to `min(m, n)`; it need not be whole. A larger rank has the full-rank capacity.

    Returns:
        The capacity in bits.
    """
    m, n = min(m, n), max(m, n)
    if r <= 0:
        return 0.0
    if r >= m:
        return capacity_full(m=m, n=n)
    low, high = 0.0, math.pi
    for _ in range(BISECTION_STEPS):
        middle = (low + high) / 2
        if _curve(m=m, n=n, phi=middle)[0] < r:
            low = middle
        else:
            high = middle
    return _curve(m=m, n=n, phi=(low + high) / 2)[1]


def adapter_capacity(*, matrices: Matrices, r: float) -> float:
    """The summed capacity of an adapter that changes `count` matrices of each `(m, n, count)` at rank `r`."""
    return sum(count * capacity(m=m, n=n, r=r) for m, n, count in matrices)


def adapter_parameters(*, matrices: Matrices, r: float) -> float:
    """The number of LoRA parameters of the adapter, `r * (m + n)` per matrix."""
    return sum(count * r * (m + n) for m, n, count in matrices)


def full_rank(*, matrices: Matrices) -> int:
    """The rank above which no matrix of the adapter gains capacity, i.e., the largest `min(m, n)`."""
    return max(min(m, n) for m, n, _ in matrices)


def rank_for(*, matrices: Matrices, bits: float) -> float:
    """The smallest rank, not necessarily whole, at which the adapter's summed capacity reaches `bits`.

    The search runs up to the largest `min(m, n)` of the adapter's matrices, since the larger matrices still gain
    capacity above the full rank of the smaller ones.

    Args:
        matrices: The matrices the adapter changes, as `(m, n, count)`.
        bits: The size of the training data in bits.

    Returns:
        The rank, or infinity when the adapter cannot hold `bits` at its full rank.
    """
    limit = float(full_rank(matrices=matrices))
    if adapter_capacity(matrices=matrices, r=limit) < bits:
        return math.inf
    low, high = 0.0, limit
    for _ in range(BISECTION_STEPS):
        middle = (low + high) / 2
        if adapter_capacity(matrices=matrices, r=middle) < bits:
            low = middle
        else:
            high = middle
    return high


def _peft_type(value: Any) -> str:
    return str(getattr(value, "value", value))


@dataclass(frozen=True, kw_only=True)
class LoRACapacity:
    """The rank at which a LoRA adapter's capacity equals the size of its training data.

    The finding speaks about the rank `r` of an `SFT` entry that trains a LoRA adapter. Its facts are the size of the
    training data in bits under the base model, over the tokens the entry's loss covers (`DataBits`), and the shapes of
    the matrices the adapter changes (`AdapterShapes`). It points to the rank at which the adapter's summed capacity
    reaches that size, with a range from half that rank to twice that rank (at most the full rank), compared by ratio.
    When the adapter cannot hold the data at full rank, it points to the full rank and says so.

    The finding says nothing about an entry that trains parameters outside the low-rank update (`modules_to_save`, a
    `bias` other than `"none"`, or a `chat_template_path` that is not a template file, with which TRL can add tokens
    and train their embeddings), and it gives no statement when the data was not measured, is empty, or when the
    adapter changes a layer that is not linear. It says nothing about `lora_alpha`, the learning rate, the number of
    epochs, or `target_modules`. Summed over many matrices, the capacity can put the rank too high by a factor of up
    to 2.5, and a training that ends early needs more rank than the finding points to.

    Attributes:
        max_examples: The largest number of examples whose size is measured, or None for every example. A sample is
            scaled to the whole dataset.
        seed: The seed of the sample.

    Reference:

        - "Predicting LoRA size for any dataset"
          Engram
          [https://engram.com/blog/lora-size](https://engram.com/blog/lora-size)
    """

    max_examples: int | None = None
    seed: int = 0

    name: ClassVar[str] = "lora-capacity"
    version: ClassVar[str] = "1"
    reference: ClassVar[str] = "https://engram.com/blog/lora-size"
    limits: ClassVar[str] = (
        "Derived for unlimited training on data sampled from the base model, and reported for one base model. "
        "It is the rank that stores the training data, which need not be the rank that behaves best on new "
        "prompts."
    )
    methods: ClassVar[tuple[str, ...]] = ("structural_control/sft",)

    def needs(self, *, method: str, arguments: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """The size of the training data and the shapes of the adapter, or None for an entry the finding does not cover.

        Args:
            method: The entry's method key.
            arguments: The entry's arguments, with their defaults filled in.

        Returns:
            `{"data": DataBits(...), "shapes": AdapterShapes(...)}`, or None.
        """
        if not arguments.get("use_peft") or _peft_type(arguments.get("peft_type")) != "LORA":
            return None
        if arguments.get("train_dataset") is None:
            return None
        if arguments.get("modules_to_save") or arguments.get("bias", "none") != "none":
            return None
        template_path = (arguments.get("training_args") or {}).get("chat_template_path")
        if template_path is not None and not (
            os.path.isfile(str(template_path)) and str(template_path).endswith((".jinja", ".j2"))
        ):
            return None
        from steerability.algorithms.structural_control.wrappers.trl.facts import AdapterShapes, DataBits

        return {
            "data": DataBits(method=method, arguments=arguments, max_examples=self.max_examples, seed=self.seed),
            "shapes": AdapterShapes(method=method, arguments=arguments),
        }

    def advise(self, *, arguments: Mapping[str, Any], facts: Mapping[str, Any]) -> list[Statement]:
        """The statement about `r`, or none (with the reason logged at INFO level).

        Args:
            arguments: The entry's arguments, with their defaults filled in.
            facts: The values of `"data"` and `"shapes"`.

        Returns:
            One statement about `r`, or none.
        """
        data, shapes = facts["data"], facts["shapes"]
        if not data.get("measured"):
            logger.info("lora-capacity gives no statement: the training data was not measured (%s).",
                        data.get("reason"))
            return []
        bits = float(data["bits"])
        if bits <= 0:
            logger.info("lora-capacity gives no statement: no token of the training data is in the loss.")
            return []
        if int(shapes["other"]) > 0:
            logger.info("lora-capacity gives no statement: the adapter changes %d layers that are not linear.",
                        int(shapes["other"]))
            return []
        matrices = [(int(m), int(n), int(count)) for m, n, count in shapes["matrices"]]
        if not matrices:
            logger.info("lora-capacity gives no statement: the adapter changes no matrix.")
            return []
        full = float(full_rank(matrices=matrices))
        numbers: dict[str, float] = {
            "data_bits": bits,
            "bits_per_rank": adapter_capacity(matrices=matrices, r=1.0),
            "matrices": sum(count for _, _, count in matrices),
        }
        rank = rank_for(matrices=matrices, bits=bits)
        if math.isfinite(rank):
            value, low, high, because = rank, rank / 2.0, min(2.0 * rank, full), SENTENCE
        else:
            value, low, high, because = full, full / 2.0, full, CANNOT_HOLD
        if int(data["sampled"]) < int(data["examples"]):
            numbers.update(
                standard_error=float(data["standard_error"]),
                sampled=int(data["sampled"]),
                examples=int(data["examples"]),
            )
            because += SAMPLED
        return [Statement(argument="r", value=value, low=low, high=high, log=True, numbers=numbers, because=because)]


__all__ = [
    "LoRACapacity",
    "adapter_capacity",
    "adapter_parameters",
    "capacity",
    "capacity_full",
    "capacity_low_rank",
    "full_rank",
    "rank_for",
]
