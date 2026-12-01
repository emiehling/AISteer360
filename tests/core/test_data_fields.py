"""Every data argument of a registered control is marked in the `data_fields` of its `Args`.

A field counts as a data argument when its annotation names a data type (`ContrastivePairs`, `LabeledExamples`,
`DataRef`, `Dataset`) or its name is `data` or ends in `_data`, `_dataset`, `_set`, or `_pool`. Such a field is in
`data_fields` or in `EXEMPT` with its reason. A data argument with another name and an annotation of `Any` is not
found by this test.
"""
import dataclasses
import typing

from steerability.algorithms.core.registry import REGISTRY

DATA_TYPES = ("ContrastivePairs", "LabeledExamples", "DataRef", "Dataset")
DATA_SUFFIXES = ("_data", "_dataset", "_set", "_pool")

# (method key, field name) -> why the field is not a data field
EXEMPT: dict[tuple[str, str], str] = {}


def _args_classes() -> list[tuple[str, type]]:
    found = []
    for category, bucket in REGISTRY.items():
        for name, method in bucket.items():
            args_cls = method.control_cls.Args
            if args_cls is not None:
                found.append((f"{category}/{name}", args_cls))
    return found


def _annotation_text(args_cls: type, field: dataclasses.Field) -> str:
    try:
        hints = typing.get_type_hints(args_cls)
    except Exception:
        hints = {}
    annotation = hints.get(field.name, field.type)
    return annotation if isinstance(annotation, str) else repr(annotation)


def _looks_like_data(args_cls: type, field: dataclasses.Field) -> bool:
    if field.name == "data" or field.name.endswith(DATA_SUFFIXES):
        return True
    text = _annotation_text(args_cls, field)
    return any(name in text for name in DATA_TYPES)


def test_every_field_that_looks_like_data_is_a_data_field_or_exempt():
    unmarked = []
    for key, args_cls in _args_classes():
        for field in dataclasses.fields(args_cls):
            if not field.init or not _looks_like_data(args_cls, field):
                continue
            if field.name not in args_cls.data_fields and (key, field.name) not in EXEMPT:
                unmarked.append(f"{key}.{field.name}")
    assert unmarked == []


def test_every_data_field_is_an_init_field_of_its_class():
    wrong = []
    for key, args_cls in _args_classes():
        names = {field.name for field in dataclasses.fields(args_cls) if field.init}
        wrong.extend(f"{key}.{name}" for name in args_cls.data_fields if name not in names)
    assert wrong == []
