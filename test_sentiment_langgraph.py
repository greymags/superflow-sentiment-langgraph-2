"""Unit tests for sentiment_langgraph.

The module wraps two LLM calls (summarizer + drafter), a human-in-the-loop
approval interrupt, and a pass-through node. All LLM/network interaction is
mocked so the tests are deterministic and require no OpenAI key.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

# ChatOpenAI is constructed at import time; give it a dummy key so import never
# depends on the caller's environment.
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy")

import sentiment_langgraph as slg
from langgraph.graph import END, START
from langgraph.types import Command


def _fake_response(content: str) -> SimpleNamespace:
    """Mimic a LangChain AIMessage: only `.content` is read by the code."""
    return SimpleNamespace(content=content)


# ---------------------------------------------------------------------------
# summarizer_node
# ---------------------------------------------------------------------------

def test_summarizer_node_returns_stripped_output(monkeypatch):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _fake_response("  A short summary.  ")
    monkeypatch.setattr(slg, "_summarizer_llm", mock_llm)

    state = {"input": {"chatInput": "Please send the report."}}
    result = slg.summarizer_node(state)

    assert result == {"summarizer": {"output": "A short summary."}}


def test_summarizer_node_passes_email_and_system_prompt(monkeypatch):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _fake_response("summary")
    monkeypatch.setattr(slg, "_summarizer_llm", mock_llm)

    slg.summarizer_node({"input": {"chatInput": "email body text"}})

    (messages,), _ = mock_llm.invoke.call_args
    system_msg, human_msg = messages
    assert "Summarize the incoming email" in system_msg.content
    assert human_msg.content == "email body text"


def test_summarizer_node_missing_input_raises(monkeypatch):
    monkeypatch.setattr(slg, "_summarizer_llm", MagicMock())
    with pytest.raises(KeyError):
        slg.summarizer_node({})


# ---------------------------------------------------------------------------
# drafter_node
# ---------------------------------------------------------------------------

def test_drafter_node_returns_stripped_output(monkeypatch):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _fake_response("\nDear Alice, ...\n")
    monkeypatch.setattr(slg, "_drafter_llm", mock_llm)

    state = {
        "input": {"chatInput": "original email"},
        "summarizer": {"output": "the summary"},
    }
    result = slg.drafter_node(state)

    assert result == {"drafter": {"output": "Dear Alice, ..."}}


def test_drafter_node_prompt_combines_email_and_summary(monkeypatch):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = _fake_response("draft")
    monkeypatch.setattr(slg, "_drafter_llm", mock_llm)

    slg.drafter_node({
        "input": {"chatInput": "ORIGINAL"},
        "summarizer": {"output": "SUMMARY"},
    })

    (messages,), _ = mock_llm.invoke.call_args
    system_msg, human_msg = messages
    assert "friendly, professional reply" in system_msg.content
    assert "Original email:\nORIGINAL" in human_msg.content
    assert "Summary:\nSUMMARY" in human_msg.content


# ---------------------------------------------------------------------------
# approve_node
# ---------------------------------------------------------------------------

def _approve_state():
    return {
        "summarizer": {"output": "sum"},
        "drafter": {"output": "the draft reply"},
    }


def test_approve_node_approved_routes_to_replace_with_tool(monkeypatch):
    decision = {"approved": True, "comment": "looks good"}
    monkeypatch.setattr(slg, "interrupt", lambda payload: decision)

    cmd = slg.approve_node(_approve_state())

    assert isinstance(cmd, Command)
    assert cmd.goto == "replace_with_tool"
    assert cmd.update == {"approval_result": decision}


def test_approve_node_rejected_routes_to_end(monkeypatch):
    decision = {"approved": False, "comment": "no"}
    monkeypatch.setattr(slg, "interrupt", lambda payload: decision)

    cmd = slg.approve_node(_approve_state())

    assert cmd.goto == END
    assert cmd.update == {"approval_result": decision, "final_output": ""}


def test_approve_node_defaults_to_rejected_when_key_absent(monkeypatch):
    monkeypatch.setattr(slg, "interrupt", lambda payload: {})

    cmd = slg.approve_node(_approve_state())

    assert cmd.goto == END
    assert cmd.update["final_output"] == ""


def test_approve_node_interrupt_payload_contents(monkeypatch):
    captured = {}

    def fake_interrupt(payload):
        captured.update(payload)
        return {"approved": True}

    monkeypatch.setattr(slg, "interrupt", fake_interrupt)

    slg.approve_node(_approve_state())

    assert captured["summary"] == "sum"
    assert captured["draft"] == "the draft reply"
    assert "Review the AI-generated reply" in captured["message"]
    assert "the draft reply" in captured["message"]


# ---------------------------------------------------------------------------
# replace_with_tool_node
# ---------------------------------------------------------------------------

def test_replace_with_tool_node_passes_through_drafter_output():
    state = {"drafter": {"output": "final reply"}}
    assert slg.replace_with_tool_node(state) == {"final_output": "final reply"}


# ---------------------------------------------------------------------------
# build_graph
# ---------------------------------------------------------------------------

def test_build_graph_registers_all_nodes():
    graph = slg.build_graph()
    assert set(graph.nodes) >= {
        "summarizer",
        "drafter",
        "approve",
        "replace_with_tool",
    }


def test_build_graph_compiles():
    compiled = slg.build_graph().compile()
    assert compiled is not None


# ---------------------------------------------------------------------------
# create_app
# ---------------------------------------------------------------------------

def test_create_app_has_checkpointer():
    app = slg.create_app()
    assert app.checkpointer is not None


def test_end_to_end_approved_flow(monkeypatch):
    """Full graph run with mocked LLMs, pausing at the interrupt then resuming
    with an approval, producing the drafter output as final_output."""
    sum_llm = MagicMock()
    sum_llm.invoke.return_value = _fake_response("SUMMARY TEXT")
    draft_llm = MagicMock()
    draft_llm.invoke.return_value = _fake_response("DRAFT REPLY")
    monkeypatch.setattr(slg, "_summarizer_llm", sum_llm)
    monkeypatch.setattr(slg, "_drafter_llm", draft_llm)

    app = slg.create_app()
    config = {"configurable": {"thread_id": "test-thread"}}

    result = app.invoke({"input": {"chatInput": "hello"}}, config)
    assert "__interrupt__" in result

    final = app.invoke(Command(resume={"approved": True}), config)
    assert final["final_output"] == "DRAFT REPLY"


def test_end_to_end_rejected_flow(monkeypatch):
    sum_llm = MagicMock()
    sum_llm.invoke.return_value = _fake_response("SUMMARY TEXT")
    draft_llm = MagicMock()
    draft_llm.invoke.return_value = _fake_response("DRAFT REPLY")
    monkeypatch.setattr(slg, "_summarizer_llm", sum_llm)
    monkeypatch.setattr(slg, "_drafter_llm", draft_llm)

    app = slg.create_app()
    config = {"configurable": {"thread_id": "test-thread-rejected"}}

    app.invoke({"input": {"chatInput": "hello"}}, config)
    final = app.invoke(Command(resume={"approved": False}), config)

    assert final.get("final_output", "") == ""
