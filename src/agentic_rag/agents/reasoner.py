from __future__ import annotations
import os
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from ..state import AgentState

_llm = ChatAnthropic(
    model=os.getenv("REASONER_MODEL", "claude-3-5-sonnet-20241022"),
    temperature=0.1,
)

_REASON_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a precise reasoning assistant. You will be given a question and "
        "a set of retrieved document chunks. Your job is to:\n"
        "1. Reason step-by-step across the documents (show your chain of thought)\n"
        "2. Produce a final answer that is strictly grounded in the provided documents\n"
        "3. Cite documents using bracket notation [1], [2], etc.\n"
        "4. Do NOT include information not present in the documents.\n\n"
        "If a previous verification attempt failed, the feedback will be provided — "
        "use it to improve your answer.\n\n"
        "Format:\n"
        "<reasoning>\n...step by step reasoning...\n</reasoning>\n"
        "<answer>\n...final cited answer...\n</answer>"
    )),
    ("human", (
        "Question: {query}\n\n"
        "Retrieved Documents:\n{context}\n\n"
        "{feedback_section}"
    )),
])


def _format_context(docs: list) -> str:
    return "\n\n".join(
        f"[{i+1}] {d.title}\n{d.content}" for i, d in enumerate(docs)
    )


def _parse_response(text: str) -> tuple[str, str]:
    reasoning, answer = "", ""
    if "<reasoning>" in text and "</reasoning>" in text:
        reasoning = text.split("<reasoning>")[1].split("</reasoning>")[0].strip()
    if "<answer>" in text and "</answer>" in text:
        answer = text.split("<answer>")[1].split("</answer>")[0].strip()
    return reasoning, answer or text.strip()


async def reasoner_node(state: AgentState) -> dict:
    feedback_section = ""
    if state.verification and not state.verification.passed:
        feedback_section = f"Previous verification feedback: {state.verification.feedback}"

    context = _format_context(state.retrieved_docs)
    response = await _llm.ainvoke(
        _REASON_PROMPT.format_messages(
            query=state.query,
            context=context,
            feedback_section=feedback_section,
        )
    )

    reasoning, answer = _parse_response(response.content)
    return {"reasoning_trace": reasoning, "draft_answer": answer}
