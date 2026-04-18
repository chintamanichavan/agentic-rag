from __future__ import annotations
import os
from openai import AsyncOpenAI

_client = AsyncOpenAI()
_MODEL  = os.getenv("EMBED_MODEL", "text-embedding-3-small")


async def embed_query(text: str) -> list[float]:
    response = await _client.embeddings.create(input=text, model=_MODEL)
    return response.data[0].embedding


async def embed_batch(texts: list[str]) -> list[list[float]]:
    response = await _client.embeddings.create(input=texts, model=_MODEL)
    return [d.embedding for d in response.data]
