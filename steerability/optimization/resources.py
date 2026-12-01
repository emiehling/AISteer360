"""The data of a study, each value with the benchmark items it was drawn from.

A study keeps the benchmark items that a fit uses out of both pools (`Study.fit_item_ids`). A `Resources` record gives
each dataset of a study a name and the items of the study's benchmarks it contains or was derived from, and
`Resources.fit_item_ids` computes the fit items from it. `split_items(exclude=...)` then leaves them out of the pools,
and `check_resources` gives the data arguments of a space whose value is not a value of the record. The record is
built in front of `structures(...)` and reaches no engine.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from steerability.algorithms.core.recipe import Choice

if TYPE_CHECKING:
    from steerability.algorithms.core.recipe import Template


@dataclass(frozen=True, kw_only=True, eq=False)
class Resource:
    """Something that contains examples, with the benchmark items it was drawn from.

    Attributes:
        value: The dataset, pairs, or examples, as an entry takes them.
        drawn_from: Mapping from a benchmark's id to the ids of its items that the value contains or was derived
            from. An empty mapping says that the value was drawn from no benchmark of the study.
    """

    value: Any
    drawn_from: Mapping[str, Collection[str]] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True, eq=False)
class Resources:
    """The data of a study by name.

    A record belongs to one set of benchmarks, and the study's checks refuse fit items of a benchmark that is not in
    the study. Two records compare by identity, since comparing them by value would compare datasets.

    Attributes:
        items: Mapping from name to resource.
    """

    items: Mapping[str, Resource]

    def __post_init__(self) -> None:
        for name, item in self.items.items():
            if not isinstance(item, Resource):
                raise TypeError(f"Resources.items[{name!r}] must be a Resource; got {type(item).__name__}.")

    def value(self, *, name: str) -> Any:
        """The value of a resource, the same object the record was given.

        Args:
            name: The resource's name.

        Returns:
            The value.

        Raises:
            KeyError: If the record has no resource of that name (the message lists the names it has).
        """
        if name not in self.items:
            raise KeyError(f"The record has no resource {name!r}; its resources are {sorted(self.items)}.")
        return self.items[name].value

    def fit_item_ids(self) -> dict[str, frozenset[str]]:
        """The items each benchmark lends to the data of the study, i.e., the union of `drawn_from` by benchmark id.

        Every resource counts, whether or not an entry uses it, so two studies built from one record have the same
        pools.

        Returns:
            Mapping from benchmark id to item ids, for `Study.fit_item_ids` and `split_items(exclude=...)`.
        """
        found: dict[str, set[str]] = {}
        for item in self.items.values():
            for benchmark_id, item_ids in item.drawn_from.items():
                found.setdefault(str(benchmark_id), set()).update(str(item_id) for item_id in item_ids)
        return {benchmark_id: frozenset(item_ids) for benchmark_id, item_ids in found.items()}


def check_resources(*, space: Mapping[str, Template], resources: Resources) -> dict[str, tuple[str, ...]]:
    """The data arguments of a space whose value is not a value of the resources, by structure.

    For each enabled entry of each structure, each argument that the entry's `Args` lists in `data_fields` is read. An
    argument that is absent or None is skipped, and each value of a `Choice` is read on its own. A value is known when
    it is, by identity, the `value` of a resource, since an equal copy of a dataset is another object with no stated
    origin. Each path `"<entry name>.<argument>"` with a value that is not known is reported once.

    The check does not cover a control from outside the toolkit whose `Args` does not set `data_fields`, things fitted
    elsewhere and passed in (the path of a loader, a `memory=` given to `GEPA`, `PRewrite`, or `CPO`, a fitted
    `ProbeSet`, or the models a merge combines), and a callable that reads data of its own (a row scorer or a reward
    function).

    Args:
        space: Mapping from structure name to template, e.g., the result of `structures`.
        resources: The record of the study's data.

    Returns:
        Mapping from each structure with an unknown data argument to its paths, in the order of `space`. It is empty
        when every data argument is a value of the record.
    """
    from steerability.algorithms.core.registry import resolve_method_key

    known = {id(item.value) for item in resources.items.values()}
    found: dict[str, tuple[str, ...]] = {}
    for structure, template in space.items():
        paths: list[str] = []
        for item, name in zip(template.entries, template.names):
            if not item.enabled:
                continue
            args_cls = resolve_method_key(item.method).control_cls.Args
            for argument in getattr(args_cls, "data_fields", ()) if args_cls is not None else ():
                value = item.args.get(argument)
                if value is None:
                    continue
                values = value.values if isinstance(value, Choice) else (value,)
                path = f"{name}.{argument}"
                unknown = [candidate for candidate in values if candidate is not None and id(candidate) not in known]
                if unknown and path not in paths:
                    paths.append(path)
        if paths:
            found[structure] = tuple(paths)
    return found


__all__ = ["Resource", "Resources", "check_resources"]
