"""The LoRA capacity finding on the tiny hub-hosted Llama of the CI models, with its facts resolved by a factory."""
import pytest

pytest.importorskip("inspect_ai")

from datasets import Dataset

from steerability.algorithms.core.fits import FitCache
from steerability.algorithms.core.protocol import Protocol
from steerability.algorithms.core.recipe import Choice, entry
from steerability.algorithms.core.store import Store
from steerability.algorithms.core.sweeps import PipelineFactory
from steerability.algorithms.input_control.system_prompt.control import SystemPrompt
from steerability.algorithms.structural_control.wrappers.trl.sfttrainer.control import SFT
from steerability.optimization import Constraint, Study, advise_space, optional, split_items, structures
from steerability.optimization.findings import LoRACapacity
from steerability.optimization.search.loop import run_study
from tests.optimization.helpers import MARGIN, SMALL, Truth, benchmarks

MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
CPU = {"use_cpu": True, "bf16": False, "fp16": False}
DATASET = Dataset.from_dict({"text": ["a formal reply to the letter", "another formal reply", "a third reply"]})


def _space():
    lora = entry(SFT, name="lora", train_dataset=DATASET, use_peft=True, r=Choice(values=(1, 2, 4)),
                 load_best_model_at_end=False, report_to="none", training_args=dict(CPU))
    prompt = entry(SystemPrompt, name="prompt", text=Choice(values=("be formal", "be brief")))
    return structures(optional(lora), optional(prompt))


def test_advise_space_with_the_capacity_finding_on_a_tiny_model(tmp_path):
    store = Store.open(root=tmp_path / "store")
    factory = PipelineFactory(Protocol.create(MODEL), store=store, device_map=None)
    try:
        advice = advise_space(space=_space(), findings=[LoRACapacity()], factory=factory)
        loads = factory.stats.model_loads
        again = advise_space(space=_space(), findings=[LoRACapacity()], factory=factory)
    finally:
        factory.release()
    assert loads == 1 and factory.stats.model_loads == 1
    assert [item.structure for item in advice] == ["lora", "lora+prompt"]
    assert [item.line() for item in again] == [item.line() for item in advice]
    cache = FitCache(factory.protocol, "base", store)
    stored = [cache.get(digest) for digest in advice[0].facts]
    (data,) = [value for value in stored if "measured" in value]
    assert data["measured"] and advice[0].statement.numbers["data_bits"] == data["bits"]
    assert advice[0].path == "lora.r" and advice[0].bound == 1


def _study(store):
    capability, behavior = benchmarks(lambda recipe, item_id: Truth(), capability_items=1200, behavior_items=300)
    for benchmark in (capability, behavior):
        benchmark.prepare(store)
    return Study(
        name="tiny-findings",
        protocol=Protocol.create(MODEL, generate_defaults={"temperature": 0}),
        space=_space(),
        objective=behavior,
        constraints=(Constraint(benchmark=capability, margin=MARGIN),),
        pools={
            capability.id: split_items(capability, held_out=400, seed=0),
            behavior.id: split_items(behavior, held_out=100, seed=0),
        },
        settings=SMALL,
    )


def test_a_run_with_the_capacity_finding_resolves_its_facts_once(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    stats = []
    for _ in range(2):
        factory = PipelineFactory(study.protocol, store=store, device_map=None)
        run_study(study=study, phases=[], store=store, factory=factory, findings=[LoRACapacity()],
                  allow_infeasible=True)
        stats.append(factory.stats)
    rows = store.execute("SELECT structure, path, facts FROM advice ORDER BY rowid").fetchall()
    assert [(structure, path) for structure, path, _ in rows] == [("lora", "lora.r"), ("lora+prompt", "lora.r")]
    assert rows[0][2] == rows[1][2]
    base = store.execute("SELECT COUNT(*) FROM fits WHERE weights_context = 'base'").fetchone()[0]
    assert base == 2
    assert stats[0].fits_run == 2 and stats[1].fits_run == 0 and stats[1].fits_reused >= 2
