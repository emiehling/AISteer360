"""Tests for the agent proposer, with scripted models in place of a language model.

A scripted model is a list of replies, each an assistant message or a function of the episode's messages that returns
one. The resume test runs its second episode in another interpreter on the same run directory and store.
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

from datasets import Dataset

from steerability.algorithms.core.recipe import Choice, entry
from steerability.algorithms.core.store import Store
from steerability.algorithms.input_control.system_prompt.control import SystemPrompt
from steerability.algorithms.structural_control.wrappers.trl.sfttrainer.control import SFT
from steerability.optimization import Candidate, optional, structures
from steerability.optimization.evaluation.archive import Archive, ArchiveEntry, ArchiveView
from steerability.optimization.findings import Statement
from steerability.optimization.search.description import candidate_document, describe_advice
from steerability.optimization.search.loop import SearchPhase, run_study
from steerability.optimization.search.proposers import AgentProposer
from steerability.optimization.search.proposers.agent import FINDINGS_NOTE, TOOLS, chat_model
from tests.optimization.helpers import FixedFinding, StubFactory, Truth, build_study, caa_template, prompt_template

TEXTS = ("be brief", "be formal", "be kind", "be exact", "be polite", "be warm")
GOAL = "The behavior score measures how formal the reply reads."
NOTE = "Formal and exact texts come first."
REPOSITORY = Path(__file__).resolve().parents[2]


def _gain(recipe, item_id):
    return Truth(gain=0.1)


def tool_call(*, name, **arguments):
    """One tool call of an assistant message."""
    return {"id": f"call-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def proposal(*texts):
    """A `propose` call with one `prompt` candidate per text."""
    candidates = [{"structure": "prompt", "values": {"prompt.text": text}} for text in texts]
    return tool_call(name="propose", candidates=candidates)


def reply(*calls, content=""):
    """An assistant message with tool calls."""
    return {"content": content, "tool_calls": list(calls)}


class Scripted:
    """A model that answers each request with the next scripted reply and keeps the requests it was sent."""

    def __init__(self, *, replies):
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    def __call__(self, *, messages, tools):
        self.requests.append([dict(message) for message in messages])
        answer = self.replies.pop(0)
        return answer(messages) if callable(answer) else answer

    def tool_replies(self, *, request=-1):
        return [message["content"] for message in self.requests[request] if message["role"] == "tool"]


def _study(store):
    return build_study(store=store, truth=_gain, space={"prompt": prompt_template(texts=TEXTS)})


def _agent(study, tmp_path, model, **options):
    return AgentProposer(study=study, run_dir=tmp_path / "run", llm=model, goal=GOAL, **options)


def _entry(study, *, candidate, status, stage, reason, fitness, summary):
    return ArchiveEntry(
        candidate_id=study.candidate_id(candidate=candidate),
        structure=candidate.structure,
        values=candidate.values,
        status=status,
        stage=stage,
        reason=reason,
        fitness=fitness,
        summary=summary,
    )


def test_an_episode_reads_the_archive_takes_notes_and_proposes_a_batch_that_is_recorded(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    model = Scripted(
        replies=[
            reply(tool_call(name="describe", structure="prompt"), tool_call(name="archive")),
            reply(tool_call(name="note", text=NOTE), proposal(*TEXTS[:4])),
        ],
    )
    archive = run_study(
        study=study,
        phases=[SearchPhase(engine=_agent(study, tmp_path, model), candidates=4)],
        store=store,
        factory=StubFactory(protocol=study.protocol),
    )
    assert {entry.values["prompt.text"] for entry in archive.view()} == set(TEXTS[:4])
    describe, counts = model.tool_replies()[:2]
    assert "`prompt.text`: one of" in describe and "For instance, a candidate of this structure is" in describe
    assert counts == "- `prompt`: 0 evaluated, 0 accepted"
    system, opening = model.requests[0]
    assert system["role"] == "system" and GOAL in system["content"]
    assert "This is the first episode. Candidates to start from:" in opening["content"]
    assert (tmp_path / "run" / "notes.md").read_text() == f"{NOTE}\n\n"
    (episode,) = sorted((tmp_path / "run" / "episodes").glob("*.json"))
    assert json.loads(episode.read_text())[-1]["content"] == "4 candidate(s) will be evaluated."


def test_a_proposal_lists_why_candidates_were_not_taken_and_the_episode_goes_on(tmp_path):
    store = Store.open(root=tmp_path / "store")
    space = {"prompt": prompt_template(texts=TEXTS), "other": prompt_template(texts=TEXTS)}
    study = build_study(store=store, truth=_gain, space=space)
    known = Candidate(structure="prompt", values={"prompt.text": "be brief"})
    rejected = _entry(
        study,
        candidate=known,
        status="rejected",
        stage=2,
        reason="no_behavior_gain",
        fitness=0.0,
        summary={"gain": -0.01},
    )
    refused = tool_call(
        name="propose",
        candidates=[
            {"structure": "other", "values": {"prompt.text": "be formal"}},
            {"structure": "prompt", "values": {"prompt.text": "be loud"}},
            {"structure": "prompt", "values": {"prompt.text": "be brief"}},
            "not a candidate",
        ],
    )
    lookup = tool_call(name="lookup", candidate={"structure": "prompt", "values": dict(known.values)})
    model = Scripted(
        replies=[
            reply(refused),
            reply(lookup, content="Let me look."),
            reply(tool_call(name="archive", structure="prompt")),
            reply(proposal("be formal", "be kind")),
        ],
    )
    agent = _agent(study, tmp_path, model, structures=["prompt"])
    proposed = agent.ask(view=ArchiveView(entries=(rejected,)), n=4)
    assert [candidate.values["prompt.text"] for candidate in proposed] == ["be formal", "be kind"]
    first, looked_up, digest = model.tool_replies(request=3)
    assert first.startswith("No candidate was taken:")
    assert "candidate 0: The structure 'other' is not one of ['prompt']." in first
    assert "candidate 1:" in first and "candidate 3:" in first
    assert "1 valid candidate(s) were evaluated or proposed before" in first
    assert json.loads(looked_up) == {
        "fitness": 0.0,
        "reason": "no_behavior_gain",
        "stage": 2,
        "status": "rejected",
        "summary": {"gain": -0.01},
    }
    assert '{"prompt.text":"be brief"} -> no_behavior_gain, gain -0.01' in digest and "- none yet" in digest


def test_an_episode_without_a_proposal_ends_at_its_step_limit_and_returns_no_candidate(tmp_path, caplog):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    model = Scripted(replies=[{"content": "I am thinking."}] * 3)
    agent = _agent(study, tmp_path, model, max_steps=3, episodes_per_ask=1)
    with caplog.at_level("WARNING", logger="steerability.optimization.search.proposers.agent"):
        assert agent.ask(view=ArchiveView(entries=()), n=4) == []
    assert "ended after 3 replies without a proposal" in caplog.text
    assert model.requests[-1][-1] == {
        "role": "user",
        "content": "Call a tool; `propose` with up to 4 candidates ends the episode.",
    }


def test_an_ask_runs_another_episode_when_one_ends_without_a_proposal(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    silent = {"content": "I am thinking."}
    model = Scripted(replies=[silent, reply(proposal("be formal"))])
    proposed = _agent(study, tmp_path, model, max_steps=1).ask(view=ArchiveView(entries=()), n=4)
    assert [candidate.values["prompt.text"] for candidate in proposed] == ["be formal"]
    assert len(list((tmp_path / "run" / "episodes").glob("*.json"))) == 2
    model = Scripted(replies=[silent, silent])
    assert _agent(study, tmp_path, model, max_steps=1).ask(view=ArchiveView(entries=()), n=4) == []
    assert len(model.requests) == 2 and len(list((tmp_path / "run" / "episodes").glob("*.json"))) == 4


def test_every_tool_call_of_a_reply_is_answered_and_a_second_proposal_is_refused(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    model = Scripted(
        replies=[
            reply(proposal("be formal"), tool_call(name="note", text=NOTE), proposal("be kind")),
        ],
    )
    agent = _agent(study, tmp_path, model)
    proposed = agent.ask(view=ArchiveView(entries=()), n=4)
    assert [candidate.values["prompt.text"] for candidate in proposed] == ["be formal"]
    assert (tmp_path / "run" / "notes.md").read_text() == f"{NOTE}\n\n"
    (episode,) = (tmp_path / "run" / "episodes").glob("*.json")
    answers = [message["content"] for message in json.loads(episode.read_text()) if message["role"] == "tool"]
    assert answers == [
        "1 candidate(s) will be evaluated.",
        "Noted.",
        "A proposal of this episode was taken already, and this one is not.",
    ]


def test_with_fits_closed_an_untrained_proposal_is_refused_and_describe_gives_the_trained_values(tmp_path):
    store = Store.open(root=tmp_path / "store")
    dataset = Dataset.from_dict({"text": ["a formal reply"]})
    sft = entry(SFT, name="sft", train_dataset=dataset, use_peft=True, learning_rate=Choice(values=(1e-5, 1e-4)))
    prompt = entry(SystemPrompt, name="prompt", text=Choice(values=TEXTS))
    study = build_study(store=store, truth=_gain, space=structures(optional(sft), optional(prompt)))
    trained = _entry(
        study,
        candidate=Candidate(structure="sft", values={"sft.learning_rate": 1e-4}),
        status="accepted",
        stage=5,
        reason=None,
        fitness=0.1,
        summary={},
    )
    untrained = {"structure": "sft+prompt", "values": {"sft.learning_rate": 1e-5, "prompt.text": "be kind"}}
    allowed = {"structure": "sft+prompt", "values": {"sft.learning_rate": 1e-4, "prompt.text": "be kind"}}
    describe_first = tool_call(name="describe", structure="sft+prompt")
    model = Scripted(
        replies=[
            reply(describe_first, tool_call(name="propose", candidates=[untrained])),
            reply(tool_call(name="propose", candidates=[allowed])),
        ],
    )
    agent = _agent(study, tmp_path, model, structures=["sft+prompt"])
    (proposed,) = agent.ask(view=ArchiveView(entries=(trained,), fits_open=False), n=2)
    assert proposed.values == allowed["values"]
    describe, refused = model.tool_replies(request=1)
    assert '- `sft`: {"sft.learning_rate": 0.0001}' in describe
    assert "it needs a new training, and no new training may run now" in refused
    assert "No new training or merge may run now" in model.requests[0][1]["content"]


def test_an_endpoint_configuration_calls_the_chat_completions_api(monkeypatch):
    openai = pytest.importorskip("openai")
    created = []

    class Message:
        def model_dump(self, exclude_none):
            return {"role": "assistant", "content": "hello"}

    class Client:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.chat = type("Chat", (), {"completions": self})()

        def create(self, **kwargs):
            created.append(kwargs)
            return type("Completion", (), {"choices": [type("Choice", (), {"message": Message()})()]})()

    monkeypatch.setattr(openai, "OpenAI", Client)
    environment = "from-the-environment"
    monkeypatch.setenv("OPENAI_API_KEY", environment)
    model = chat_model(llm={"api_base": "http://localhost:8000/v1", "models": [{"name": "m"}], "temperature": 0.2})
    assert model(messages=[{"role": "user", "content": "hi"}], tools=[]) == {"role": "assistant", "content": "hello"}
    client, request = created
    assert client == {"base_url": "http://localhost:8000/v1", "api_key": environment}
    assert request == {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [], "temperature": 0.2}
    chat_model(llm={"api_base": "http://localhost:8000/v1", "name": "m", "api_key": "k", "timeout": 30})
    assert created[2] == {"base_url": "http://localhost:8000/v1", "api_key": "k", "timeout": 30}
    with pytest.raises(ValueError, match="api_base and a model name"):
        chat_model(llm={"models": [{"name": "m"}]})
    with pytest.raises(TypeError, match="llm must be a callable or a mapping"):
        chat_model(llm=3)


SECOND_EPISODE = '''
import sys

sys.path.insert(0, {repository!r})
from steerability.algorithms.core.store import Store
from steerability.optimization.search.loop import SearchPhase, run_study
from steerability.optimization.search.proposers import AgentProposer
from tests.optimization import test_agent
from tests.optimization.helpers import StubFactory


def second(messages):
    opening = messages[1]["content"]
    assert test_agent.NOTE in opening, opening
    assert "Evaluated candidates so far, by structure: `prompt`: 2." in opening, opening
    return test_agent.reply(test_agent.proposal("be polite", "be warm"))


store = Store.open(root={store!r})
study = test_agent._study(store)
agent = AgentProposer(
    study=study,
    run_dir={run_dir!r},
    llm=test_agent.Scripted(replies=[second]),
    goal=test_agent.GOAL,
)
run_study(
    study=study,
    phases=[SearchPhase(engine=agent, candidates=2)],
    store=store,
    factory=StubFactory(protocol=study.protocol),
)
store.close()
'''


def test_a_second_process_on_the_same_run_directory_and_store_continues_from_the_notes(tmp_path):
    store = Store.open(root=tmp_path / "store")
    study = _study(store)
    first = Scripted(replies=[reply(tool_call(name="note", text=NOTE)), reply(proposal("be formal", "be exact"))])
    run_study(
        study=study,
        phases=[SearchPhase(engine=_agent(study, tmp_path, first), candidates=2)],
        store=store,
        factory=StubFactory(protocol=study.protocol),
    )
    store.close()
    source = SECOND_EPISODE.format(
        repository=str(REPOSITORY),
        store=str(tmp_path / "store"),
        run_dir=str(tmp_path / "run"),
    )
    script = tmp_path / "second_episode.py"
    script.write_text(textwrap.dedent(source))
    completed = subprocess.run([sys.executable, str(script)], cwd=REPOSITORY, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr[-3000:]
    reopened = Store.open(root=tmp_path / "store")
    recorded = {entry.values["prompt.text"] for entry in Archive(study=_study(reopened), store=reopened).view()}
    assert recorded == {"be formal", "be exact", "be polite", "be warm"}
    assert len(list((tmp_path / "run" / "episodes").glob("*.json"))) == 2


LAYERS = (1, 2, 4, 8, 16)
NEAR = Statement(argument="layer_id", value=2.745, low=1.37, high=5.49, log=True)


class _Needing(FixedFinding):
    """A finding about CAA that needs a fact the view does not have."""

    name = "needing"

    def needs(self, *, method, arguments):
        return {"size": ("not", "a", "source")}


class _Recording(Scripted):
    """A scripted model that also keeps the tools of each request."""

    def __init__(self, *, replies):
        super().__init__(replies=replies)
        self.tools: list[list[str]] = []

    def __call__(self, *, messages, tools):
        self.tools.append([tool["function"]["name"] for tool in tools])
        return super().__call__(messages=messages, tools=tools)


def _layer_study(store):
    return build_study(store=store, truth=_gain, space={"caa": caa_template(layer_id=Choice(values=LAYERS))})


def _caa(layer_id):
    return {"structure": "caa", "values": {"caa.layer_id": layer_id}}


def _consulted(tmp_path, *calls, findings=(FixedFinding(NEAR),)):
    study = _layer_study(Store.open(root=tmp_path / "store"))
    model = _Recording(replies=[reply(*calls), reply(tool_call(name="propose", candidates=[_caa(2)]))])
    view = ArchiveView(entries=(), findings=tuple(findings))
    _agent(study, tmp_path, model).ask(view=view, n=4)
    return study, view, model, model.tool_replies()


def test_describe_returns_the_paragraph(tmp_path):
    study, view, model, (described,) = _consulted(tmp_path, tool_call(name="describe", structure="caa"))
    paragraph = describe_advice(study=study, view=view, structure="caa")
    assert paragraph and paragraph in described
    opening = model.requests[0][1]["content"]
    assert candidate_document(candidate=Candidate(structure="caa", values={"caa.layer_id": 2})) in opening


def test_consult_gives_where_the_candidates_value_lies(tmp_path):
    *_, (consulted,) = _consulted(tmp_path, tool_call(name="consult", candidate=_caa(8)))
    reply_of = json.loads(consulted)
    (item,) = reply_of["advice"]
    assert reply_of["missing"] == []
    assert (item["path"], item["finding"], item["searched"], item["value"], item["where"]) == (
        "caa.layer_id", "fixed/1", True, 8, "above",
    )
    assert (item["points_to"], item["range"], item["prefer"], item["values"]) == (2.745, [1.37, 5.49], 2, [2, 4])
    assert item["reference"] == "https://example.org/fixed" and item["limits"] == "Synthetic."


def test_consult_reports_a_missing_fact(tmp_path, monkeypatch):
    from steerability.optimization.findings import channel

    monkeypatch.setattr(channel, "source_digest", lambda source: "digest-of-" + "-".join(source))
    *_, (consulted,) = _consulted(tmp_path, tool_call(name="consult", candidate=_caa(8)), findings=(_Needing(),))
    assert json.loads(consulted) == {"advice": [], "missing": ["needing/1 on caa: size"]}


def test_consult_refuses_an_invalid_candidate(tmp_path):
    other = {"structure": "prompt", "values": {"prompt.text": "be formal"}}
    *_, replies = _consulted(
        tmp_path,
        tool_call(name="consult", candidate=other),
        {**tool_call(name="consult", candidate=_caa(3)), "id": "call-second"},
        {**tool_call(name="consult", candidate="not a candidate"), "id": "call-third"},
    )
    assert "is not one of ['caa']" in replies[0]
    assert replies[1].startswith("The candidate is invalid") and replies[2].startswith("The candidate is invalid")


def test_consult_is_offered_only_with_findings(tmp_path):
    names = [tool["function"]["name"] for tool in TOOLS]
    study = _layer_study(Store.open(root=tmp_path / "store"))
    plain = _Recording(replies=[reply(tool_call(name="consult", candidate=_caa(8))),
                                reply(tool_call(name="propose", candidates=[_caa(2)]))])
    _agent(study, tmp_path / "plain", plain).ask(view=ArchiveView(entries=()), n=4)
    assert plain.tools[0] == names and len(names) == 5
    assert FINDINGS_NOTE not in plain.requests[0][0]["content"]
    assert plain.tool_replies(request=1)[0] == f"There is no tool 'consult'; the tools are {names}."
    advised = _Recording(replies=[reply(tool_call(name="propose", candidates=[_caa(2)]))])
    _agent(study, tmp_path / "advised", advised).ask(view=ArchiveView(entries=(), findings=(FixedFinding(NEAR),)), n=4)
    assert advised.tools[0] == [*names, "consult"]
    assert FINDINGS_NOTE in advised.requests[0][0]["content"]
