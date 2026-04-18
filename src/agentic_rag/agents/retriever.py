from __future__ import annotations
import os
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from ..state import AgentState, RetrievedDoc
from ..retrieval.store import VectorStore

_llm = ChatAnthropic(model="claude-3-5-haiku-20241022", temperature=0)

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a query rewriting assistant. Given a user question, produce 3 "
        "diverse sub-queries that together maximise recall across a document corpus. "
        "Return only the queries, one per line, no numbering."
    )),
    ("human", "{query}"),
])


async def retriever_node(state: AgentState) -> dict:
    # Rewrite query into sub-queries for higher recall
    response = await _llm.ainvoke(_REWRITE_PROMPT.format_messages(query=state.query))
    sub_queries = [q.strip() for q in response.content.strip().splitlines() if q.strip()]

    store = VectorStore(
        url=os.environ["QDRANT_URL"],
        collection=os.environ["COLLECTION_NAME"],
    )

    # Hybrid retrieval: vector + BM25 for each sub-query, deduplicated by id
    seen: set[str] = set()
    docs: list[RetrievedDoc] = []
    for q in [state.query, *sub_queries]:
        results = await store.hybrid_search(q, top_k=3)
        for r in results:
            if r.id not in seen:
                seen.add(r.id)
                docs.append(r)

    # Re-rank by score descending, keep top N
    max_docs = int(os.getenv("MAX_RETRIEVED_DOCS", "6"))
    docs = sorted(docs, key=lambda d: d.score, reverse=True)[:max_docs]

    return {"rewritten_queries": sub_queries, "retrieved_docs": docs}
