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
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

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
# Shared utilities
# Each lyzr.llm node builds a ChatOpenAI instance and runs the same
# system/human message pattern, so both are factored out here.
# ---------------------------------------------------------------------------

# Default model shared by every lyzr.llm node.
_DEFAULT_MODEL = "gpt-4o-mini"


def make_llm(temperature: float, max_tokens: int, model: str = _DEFAULT_MODEL) -> ChatOpenAI:
    """Build a ChatOpenAI instance for a lyzr.llm node.

    Each SuperFlow lyzr.llm node carries its own model/temperature/maxTokens
    settings; this centralises their construction.
    """
    return ChatOpenAI(model=model, temperature=temperature, max_tokens=max_tokens)


def run_llm(llm: ChatOpenAI, system_prompt: str, user_content: str) -> str:
    """Invoke ``llm`` with a system + human message and return stripped text.

    Mirrors the lyzr.llm node contract: a fixed systemPrompt plus the resolved
    prompt template as the human turn, emitting the trimmed response content.
    """
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_content),
    ])
    return response.content.strip()


# Summarizer LLM  (gpt-4o-mini, temp=0.2, max_tokens=256)
_summarizer_llm = make_llm(temperature=0.2, max_tokens=256)

# Drafter LLM  (gpt-4o-mini, temp=0.4, max_tokens=1024)
_drafter_llm = make_llm(temperature=0.4, max_tokens=1024)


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
    email_text: str = state["input"]["chatInput"]

    output = run_llm(
        _summarizer_llm,
        system_prompt=(
            "Summarize the incoming email in 1–2 concise sentences. "
            "Capture the sender's intent and any actions requested. "
            "Output the summary only — no preamble."
        ),
        user_content=email_text,
    )

    return {"summarizer": {"output": output}}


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
    original_email: str = state["input"]["chatInput"]
    # {{ $('Summarizer').json.output }}  → state["summarizer"]["output"]
    summary: str = state["summarizer"]["output"]

    prompt = (
        f"Original email:\n{original_email}\n\n"
        f"Summary:\n{summary}"
    )

    output = run_llm(
        _drafter_llm,
        system_prompt=(
            "You draft a friendly, professional reply to the original email. "
            "Use the summary as context. 3–5 sentences. Match the sender's tone. "
            "Output ONLY the reply text — no preamble, no quotes."
        ),
        user_content=prompt,
    )

    return {"drafter": {"output": output}}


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
    summary: str = state["summarizer"]["output"]
    draft: str = state["drafter"]["output"]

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

    approved: bool = bool(human_decision.get("approved", False))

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
    final_reply: str = state["drafter"]["output"]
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

if __name__ == "__main__":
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
    result = app.invoke({"input": {"chatInput": email}}, config)

    # The graph pauses at interrupt(); the interrupt payload is surfaced
    # via the '__interrupt__' key in the result.
    if "__interrupt__" in result:
        interrupt_data = result["__interrupt__"][0].value
        print("--- Human approval required ---")
        print(interrupt_data["message"])
        print("\nApproving automatically for this example…\n")

        # --- Step 2: Resume with approval ---
        final = app.invoke(
            Command(resume={"approved": True}),
            config,
        )
        print("=== Final output ===")
        print(final.get("final_output", "(no output — workflow ended without approval)"))
    else:
        # Workflow completed without interrupt (edge case)
        print("=== Final output ===")
        print(result.get("final_output", "(workflow completed without HITL pause)"))
