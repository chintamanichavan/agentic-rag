from __future__ import annotations
from typing import Annotated
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages


class RetrievedDoc(BaseModel):
    id: str
    title: str
    content: str
    score: float


class VerificationResult(BaseModel):
    grounded: bool
    consistent: bool
    safe: bool
    feedback: str = ""

    @property
    def passed(self) -> bool:
        return self.grounded and self.consistent and self.safe


class AgentState(BaseModel):
    query: str
    rewritten_queries: list[str] = Field(default_factory=list)
    retrieved_docs: list[RetrievedDoc] = Field(default_factory=list)
    reasoning_trace: str = ""
    draft_answer: str = ""
    verification: VerificationResult | None = None
    final_answer: str = ""
    retry_count: int = 0
    messages: Annotated[list, add_messages] = Field(default_factory=list)
