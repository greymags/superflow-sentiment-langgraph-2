# superflow-sentiment-langgraph

**Source:** Lyzr SuperFlow workflow — `sentiment` (email reply assistant)  
**Target:** LangGraph ≥ 2.0 (LangChain ecosystem)  
**Translation:** 1:1 idiomatic port by [Framework Translator Agent](https://lyzr.ai)

---

## What this workflow does

1. **Trigger** — accepts an email (`chatInput`) as manual input  
2. **Summarizer** — GPT-4o-mini summarises the email in 1–2 sentences  
3. **Drafter** — GPT-4o-mini drafts a friendly, professional reply using the summary  
4. **Approve** — human-in-the-loop pause: reviewer approves or rejects the draft  
5. **Replace with tool** — (no-op pass-through) surfaces the approved reply; swap in a real tool (e.g. Gmail send) here

---

## Architecture

```
[START]
   │
   ▼
[summarizer]  ── GPT-4o-mini, temp=0.2, max_tokens=256
   │
   ▼
[drafter]     ── GPT-4o-mini, temp=0.4, max_tokens=1024
   │
   ▼
[approve]     ── interrupt() — human review
   │ approved                    │ rejected
   ▼                             ▼
[replace_with_tool]            [END]
   │
   ▼
[END]  →  state["final_output"]
```

---

## Quick start

```bash
pip install langgraph langchain-openai langchain-core

export OPENAI_API_KEY="sk-..."
python sentiment_langgraph.py
```

---

## Translation notes (lossy mappings)

| # | SuperFlow feature | LangGraph mapping | Gap |
|---|---|---|---|
| 1 | `waitForApproval` — durable, resource-free pause | `interrupt()` + `MemorySaver` | `MemorySaver` is in-process only; not crash-safe. Use `SqliteSaver`/`PostgresSaver` for production. |
| 2 | Exactly-once per-step semantics | Checkpointer enables resume | LangGraph resumes from last checkpoint but does not guarantee exactly-once across process death. |
| 3 | Built-in approval UI (email/Slack notification) | `interrupt()` surfaces pause to caller | The caller must implement its own notification + resume trigger. |
| 4 | `noOp` "Replace with tool" | Python pass-through node | Replace the node body with the actual downstream integration (e.g. Gmail API). |

---

## Resuming after human approval

```python
from langgraph.types import Command

config = {"configurable": {"thread_id": "your-session-id"}}

# Approve
app.invoke(Command(resume={"approved": True}), config)

# Reject
app.invoke(Command(resume={"approved": False}), config)
```

---

## Required environment variables

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | OpenAI API key for GPT-4o-mini calls |

---

## Required packages

```
langgraph>=2.0
langchain-openai
langchain-core
```
