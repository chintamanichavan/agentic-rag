from __future__ import annotations
import os
from langgraph.graph import StateGraph, END
from .state import AgentState
from .agents.retriever import retriever_node
from .agents.reasoner  import reasoner_node
from .agents.verifier  import verifier_node


def _route_after_verify(state: AgentState) -> str:
    max_retries = int(os.getenv("MAX_VERIFY_RETRIES", "3"))
    if state.verification and state.verification.passed:
        return END
    if state.retry_count >= max_retries:
        # Give up — surface best draft with a caveat appended
        return "force_end"
    return "reasoner"


def _force_end_node(state: AgentState) -> dict:
    note = "\n\n⚠️ Note: This answer could not be fully verified against source documents."
    return {"final_answer": state.draft_answer + note}


def build_graph() -> StateGraph:
    g = StateGraph(AgentState)

    g.add_node("retriever",  retriever_node)
    g.add_node("reasoner",   reasoner_node)
    g.add_node("verifier",   verifier_node)
    g.add_node("force_end",  _force_end_node)

    g.set_entry_point("retriever")
    g.add_edge("retriever", "reasoner")
    g.add_edge("reasoner",  "verifier")
    g.add_edge("force_end", END)

    g.add_conditional_edges("verifier", _route_after_verify, {
        END:          END,
        "reasoner":   "reasoner",
        "force_end":  "force_end",
    })

    return g.compile()


# Module-level compiled graph — import this in the API layer
pipeline = build_graph()
