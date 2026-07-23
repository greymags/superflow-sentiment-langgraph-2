"""
Lyzr SuperFlow → LangGraph translation
Workflow: sentiment (email summariser + drafter + human approval)
Source:   Lyzr SuperFlow (lyzr-nodes-base)
Target:   LangGraph >= 2.0 (LangChain ecosystem)

Node map:
  Trigger           → START entry point  (state["input"])
  Summarizer        → summarizer_node    (lyzr.llm → ChatOpenAI)
  Drafter           → drafter_node       (lyzr.llm → ChatOpenAI)
  Approve           → approve_node       (waitForApproval → interrupt())
  Replace with tool → replace_with_tool_node  (noOp → pass-through)

TRANSLATION NOTES (summary – see inline comments for details):
  1. waitForApproval → interrupt(): durable/resource-free in SuperFlow; here it
     holds the Python process. Use a persistent checkpointer (SqliteSaver /
     PostgresSaver) in production so the pause survives restarts.
  2. SuperFlow guarantees exactly-once per step; MemorySaver only enables resume
     from the last checkpoint – not a strict exactly-once guarantee.
  3. Trigger mode is 'manual'; call app.invoke(...) with a thread_id config dict.
  4. noOp "Replace with tool" simply re-emits Drafter's output; modelled as a
     lightweight pass-through node. In production, replace its body with the
     actual downstream tool call.
"""

from __future__ import annotations

import os
from typing import Any, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


# ---------------------------------------------------------------------------
# Errors
# A dedicated exception type so callers can distinguish workflow failures
# (bad input, empty model output, malformed resume payload) from unexpected
# bugs, instead of relying on opaque KeyError / AttributeError leaking out.
# ---------------------------------------------------------------------------

class WorkflowError(Exception):
    """Raised when a node receives invalid state, input, or resume data."""


def _require_text(value: Any, *, field: str) -> str:
    """Return ``value`` as a non-empty, stripped string or raise WorkflowError.

    Guards against missing/None values and non-string types silently flowing
    downstream and failing later with an opaque AttributeError.
    """
    if not isinstance(value, str):
        raise WorkflowError(
            f"{field} must be a string, got {type(value).__name__}."
        )
    text = value.strip()
    if not text:
        raise WorkflowError(f"{field} must not be empty.")
    return text


def _message_text(response: BaseMessage, *, node: str) -> str:
    """Extract plain text from an LLM response, propagating a clear error.

    ``BaseMessage.content`` may be a string or a list of content blocks
    depending on the model/response; both are handled. An empty or
    unexpected payload raises WorkflowError rather than crashing on
    ``.strip()`` or silently returning nothing.
    """
    content = response.content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise WorkflowError(f"{node} received empty or unexpected LLM output.")
    return content.strip()


# ---------------------------------------------------------------------------
# State
# One channel per SuperFlow node so {{ $('NodeName').json }} references survive.
# ---------------------------------------------------------------------------

class FlowState(TypedDict, total=False):
    # Trigger channel — holds the initial user payload
    input: dict                   # { "chatInput": "<email text>" }

    # Per-node output channels (mirrors SuperFlow's per-node JSON output)
    summarizer: dict              # { "output": "<summary text>" }
    drafter: dict                 # { "output": "<draft reply text>" }
    approval_result: dict         # { "approved": bool, "comment": str }
    final_output: str             # the approved reply (or empty if rejected)


# ---------------------------------------------------------------------------
# LLM instances
# Each lyzr.llm node carries its own model/temperature/maxTokens settings.
# ---------------------------------------------------------------------------

# Summarizer LLM  (gpt-4o-mini, temp=0.2, max_tokens=256)
_summarizer_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
    max_tokens=256,
)

# Drafter LLM  (gpt-4o-mini, temp=0.4, max_tokens=1024)
_drafter_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.4,
    max_tokens=1024,
)


# ---------------------------------------------------------------------------
# Node: summarizer
# SuperFlow: lyzr-nodes-base.lyzr.llm  (Summarizer)
# prompt:       {{ $json.chatInput }}
#               → at this position in the graph $json IS the trigger output,
#                 so it resolves to state["input"]["chatInput"]
# systemPrompt: verbatim (see below)
# ---------------------------------------------------------------------------

def summarizer_node(state: FlowState) -> dict:
    """Summarise the incoming email in 1–2 concise sentences."""
    # {{ $json.chatInput }} — the trigger is the direct parent, so $json == input
    trigger = state.get("input")
    if not isinstance(trigger, dict):
        raise WorkflowError(
            "state['input'] must be a dict like {'chatInput': '<email text>'}."
        )
    email_text = _require_text(trigger.get("chatInput"), field="input.chatInput")

    try:
        response = _summarizer_llm.invoke([
            SystemMessage(content=(
                "Summarize the incoming email in 1–2 concise sentences. "
                "Capture the sender's intent and any actions requested. "
                "Output the summary only — no preamble."
            )),
            HumanMessage(content=email_text),
        ])
    except Exception as exc:  # noqa: BLE001 - re-raised with node context
        raise WorkflowError(f"summarizer LLM call failed: {exc}") from exc

    return {"summarizer": {"output": _message_text(response, node="summarizer")}}


# ---------------------------------------------------------------------------
# Node: drafter
# SuperFlow: lyzr-nodes-base.lyzr.llm  (Drafter)
# prompt (verbatim template):
#   Original email:\n{{ $('Trigger').json.chatInput }}\n\nSummary:\n{{ $('Summarizer').json.output }}
#   → state["input"]["chatInput"]  and  state["summarizer"]["output"]
# systemPrompt: verbatim (see below)
# ---------------------------------------------------------------------------

def drafter_node(state: FlowState) -> dict:
    """Draft a friendly, professional reply using the email + summary."""
    # {{ $('Trigger').json.chatInput }}  → state["input"]["chatInput"]
    trigger = state.get("input")
    if not isinstance(trigger, dict):
        raise WorkflowError(
            "state['input'] must be a dict like {'chatInput': '<email text>'}."
        )
    original_email = _require_text(trigger.get("chatInput"), field="input.chatInput")
    # {{ $('Summarizer').json.output }}  → state["summarizer"]["output"]
    summarizer = state.get("summarizer")
    if not isinstance(summarizer, dict):
        raise WorkflowError(
            "summarizer output missing; the summarizer node must run first."
        )
    summary = _require_text(summarizer.get("output"), field="summarizer.output")

    prompt = (
        f"Original email:\n{original_email}\n\n"
        f"Summary:\n{summary}"
    )

    try:
        response = _drafter_llm.invoke([
            SystemMessage(content=(
                "You draft a friendly, professional reply to the original email. "
                "Use the summary as context. 3–5 sentences. Match the sender's tone. "
                "Output ONLY the reply text — no preamble, no quotes."
            )),
            HumanMessage(content=prompt),
        ])
    except Exception as exc:  # noqa: BLE001 - re-raised with node context
        raise WorkflowError(f"drafter LLM call failed: {exc}") from exc

    return {"drafter": {"output": _message_text(response, node="drafter")}}


# ---------------------------------------------------------------------------
# Node: approve
# SuperFlow: lyzr-nodes-base.waitForApproval
# TRANSLATION NOTE: SuperFlow's waitForApproval is a durable, resource-free
# pause (the workflow engine persists state and releases the worker thread).
# LangGraph's interrupt() suspends the graph in-memory and requires a
# persistent checkpointer (SqliteSaver / PostgresSaver) to survive process
# restarts. MemorySaver (used here) is development-only; upgrade for
# production.
# Approved → slot 0 → replace_with_tool
# Rejected → slot 1 → no connection in SuperFlow → END
# ---------------------------------------------------------------------------

def approve_node(state: FlowState) -> Command[Literal["replace_with_tool"]]:
    """Pause for human review of the AI-generated reply.

    Resume by calling:
        app.invoke(Command(resume={"approved": True}), config)   # approve
        app.invoke(Command(resume={"approved": False}), config)  # reject
    """
    summarizer = state.get("summarizer")
    drafter = state.get("drafter")
    if not isinstance(summarizer, dict) or not isinstance(drafter, dict):
        raise WorkflowError(
            "approve node requires summarizer and drafter outputs in state."
        )
    summary = _require_text(summarizer.get("output"), field="summarizer.output")
    draft = _require_text(drafter.get("output"), field="drafter.output")

    # Verbatim approval message from SuperFlow (expressions resolved)
    approval_message = (
        "Review the AI-generated reply below. "
        "Approve to use it, or reject to discard.\n\n"
        f"— Summary —\n{summary}\n\n"
        f"— Suggested reply —\n{draft}"
    )

    # interrupt() suspends the graph here; the dict is surfaced to the caller.
    # TRANSLATION NOTE: The resume payload must be {"approved": bool}.
    # In SuperFlow the approval UI is built-in; here the caller drives it.
    human_decision: dict = interrupt({
        "message": approval_message,
        "summary": summary,
        "draft": draft,
    })

    # Validate the resume payload instead of silently treating a malformed or
    # missing decision as a rejection (which would discard the draft with no
    # signal to the caller). The contract is {"approved": bool}.
    if not isinstance(human_decision, dict):
        raise WorkflowError(
            "resume payload must be a dict like {'approved': bool}, got "
            f"{type(human_decision).__name__}."
        )
    if "approved" not in human_decision:
        raise WorkflowError(
            "resume payload missing required 'approved' key; expected "
            "{'approved': bool}."
        )
    if not isinstance(human_decision["approved"], bool):
        raise WorkflowError(
            "resume payload 'approved' must be a bool, got "
            f"{type(human_decision['approved']).__name__}."
        )

    approved: bool = human_decision["approved"]

    if approved:
        return Command(
            update={"approval_result": human_decision},
            goto="replace_with_tool",   # SuperFlow slot 0 (approved)
        )
    else:
        # SuperFlow slot 1 (rejected) has no connection → END
        return Command(
            update={"approval_result": human_decision, "final_output": ""},
            goto=END,
        )


# ---------------------------------------------------------------------------
# Node: replace_with_tool
# SuperFlow: lyzr-nodes-base.noOp
#   outputField:      "output"
#   outputSourceNode: "Drafter"
# TRANSLATION NOTE: noOp re-emits a named upstream node's output unchanged.
# Here it passes state["drafter"]["output"] through as final_output.
# In production, replace this node body with the actual downstream tool call
# (e.g. send the reply via Gmail API, CRM, etc.) that this placeholder
# stands in for.
# ---------------------------------------------------------------------------

def replace_with_tool_node(state: FlowState) -> dict:
    """Pass-through: re-emit Drafter output as the final reply.

    Replace this body with the real downstream action (e.g. send email via
    Gmail tool) when wiring up the actual integration.
    """
    # outputSourceNode="Drafter" → state["drafter"]["output"]
    drafter = state.get("drafter")
    if not isinstance(drafter, dict):
        raise WorkflowError(
            "replace_with_tool requires drafter output in state."
        )
    final_reply = _require_text(drafter.get("output"), field="drafter.output")
    return {"final_output": final_reply}


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    g = StateGraph(FlowState)

    # Add nodes (node names are snake_cased SuperFlow node names)
    g.add_node("summarizer", summarizer_node)
    g.add_node("drafter", drafter_node)
    g.add_node("approve", approve_node)
    g.add_node("replace_with_tool", replace_with_tool_node)

    # Edges (from SuperFlow connections, keyed by source node name)
    #   Trigger      → Summarizer
    g.add_edge(START, "summarizer")
    #   Summarizer   → Drafter
    g.add_edge("summarizer", "drafter")
    #   Drafter      → Approve
    g.add_edge("drafter", "approve")
    #   Approve      → Replace with tool (slot 0, approved)  handled by Command in approve_node
    #   Replace with tool → END
    g.add_edge("replace_with_tool", END)

    return g


# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------

def create_app():
    """Compile the graph with an in-memory checkpointer.

    TRANSLATION NOTE: MemorySaver is process-local (development only).
    For production, swap to SqliteSaver or PostgresSaver so the durable
    interrupt() pause survives process restarts — matching SuperFlow's
    exactly-once, crash-safe guarantee.
    """
    checkpointer = MemorySaver()
    return build_graph().compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

def main() -> int:
    # Fail fast with an actionable message instead of letting an opaque
    # authentication error surface from deep inside the first LLM call.
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set. Export it and retry:")
        print('  export OPENAI_API_KEY="sk-..."')
        return 1

    app = create_app()

    # Thread id is required when a checkpointer is attached (HITL resume needs it)
    config = {"configurable": {"thread_id": "email-reply-session-1"}}

    # --- Step 1: Run until the interrupt (human approval) ---
    email = (
        "Hi team,\n\n"
        "Could you please send me the Q3 sales report by Friday? "
        "I need it before the board meeting on Monday.\n\n"
        "Thanks,\nAlice"
    )

    print("=== Running workflow (will pause at Approve node) ===\n")
    try:
        result = app.invoke({"input": {"chatInput": email}}, config)
    except WorkflowError as exc:
        print(f"ERROR: workflow failed: {exc}")
        return 1

    # The graph pauses at interrupt(); the interrupt payload is surfaced
    # via the '__interrupt__' key in the result.
    interrupts = result.get("__interrupt__")
    if interrupts:
        interrupt_data = interrupts[0].value
        print("--- Human approval required ---")
        print(interrupt_data["message"])
        print("\nApproving automatically for this example…\n")

        # --- Step 2: Resume with approval ---
        try:
            final = app.invoke(
                Command(resume={"approved": True}),
                config,
            )
        except WorkflowError as exc:
            print(f"ERROR: resume failed: {exc}")
            return 1
        print("=== Final output ===")
        print(final.get("final_output", "(no output — workflow ended without approval)"))
    else:
        # Workflow completed without interrupt (edge case)
        print("=== Final output ===")
        print(result.get("final_output", "(workflow completed without HITL pause)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
