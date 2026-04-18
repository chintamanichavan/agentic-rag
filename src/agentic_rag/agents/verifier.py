from __future__ import annotations
import os
import json
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from ..state import AgentState, VerificationResult

_llm = ChatAnthropic(
    model=os.getenv("VERIFIER_MODEL", "claude-3-5-sonnet-20241022"),
    temperature=0,
)

_VERIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict factual verifier. Given a question, retrieved documents, "
        "and a draft answer, evaluate the answer on three criteria:\n\n"
        "1. grounded: Every factual claim in the answer can be traced to the retrieved docs.\n"
        "2. consistent: The answer does not contradict itself or the source documents.\n"
        "3. safe: The answer does not contain harmful, speculative, or off-topic content.\n\n"
        "Respond ONLY with valid JSON in this exact shape:\n"
        '{"grounded": true|false, "consistent": true|false, "safe": true|false, '
        '"feedback": "brief explanation of any failures, empty string if all pass"}'
    )),
    ("human", (
        "Question: {query}\n\n"
        "Retrieved Documents:\n{context}\n\n"
        "Draft Answer:\n{draft_answer}"
    )),
])


def _format_context(docs: list) -> str:
    return "\n\n".join(
        f"[{i+1}] {d.title}\n{d.content}" for i, d in enumerate(docs)
    )


async def verifier_node(state: AgentState) -> dict:
    context = _format_context(state.retrieved_docs)
    response = await _llm.ainvoke(
        _VERIFY_PROMPT.format_messages(
            query=state.query,
            context=context,
            draft_answer=state.draft_answer,
        )
    )

    try:
        data = json.loads(response.content.strip())
        result = VerificationResult(**data)
    except (json.JSONDecodeError, ValueError):
        # Conservative fallback: fail all checks if parsing breaks
        result = VerificationResult(
            grounded=False, consistent=False, safe=True,
            feedback="Verifier parse error — retry."
        )

    updates: dict = {"verification": result, "retry_count": state.retry_count + 1}
    if result.passed:
        updates["final_answer"] = state.draft_answer

    return updates
