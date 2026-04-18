from __future__ import annotations
from dataclasses import dataclass
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from rank_bm25 import BM25Okapi
from .embedder import embed_query
from ..state import RetrievedDoc


@dataclass
class VectorStore:
    url: str
    collection: str
    api_key: str = ""

    def __post_init__(self) -> None:
        self._client = AsyncQdrantClient(url=self.url, api_key=self.api_key or None)

    async def hybrid_search(
        self,
        query: str,
        top_k: int = 6,
        filter_: Filter | None = None,
    ) -> list[RetrievedDoc]:
        vector = await embed_query(query)

        results = await self._client.search(
            collection_name=self.collection,
            query_vector=vector,
            limit=top_k * 2,    # over-fetch for BM25 re-ranking
            query_filter=filter_,
            with_payload=True,
        )

        if not results:
            return []

        # BM25 re-ranking over the over-fetched candidates
        corpus = [r.payload.get("content", "") for r in results]  # type: ignore[union-attr]
        tokenised = [doc.split() for doc in corpus]
        bm25 = BM25Okapi(tokenised)
        bm25_scores = bm25.get_scores(query.split())

        scored = [
            (r, float(r.score) * 0.6 + float(bm25_scores[i]) * 0.4)
            for i, r in enumerate(results)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            RetrievedDoc(
                id=str(r.id),
                title=r.payload.get("title", "Untitled"),  # type: ignore[union-attr]
                content=r.payload.get("content", ""),       # type: ignore[union-attr]
                score=score,
            )
            for r, score in scored[:top_k]
        ]
