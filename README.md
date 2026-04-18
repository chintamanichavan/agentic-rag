# agentic-rag

An agentic retrieval-augmented generation pipeline. LangGraph orchestrates the agent loop; Qdrant stores embeddings; FastAPI exposes the service. Includes BM25 hybrid retrieval and a ragas evaluation harness.

## Stack

- **Orchestration** — LangGraph
- **LLMs** — LangChain wrappers for Anthropic + OpenAI
- **Vector store** — Qdrant
- **Embeddings** — sentence-transformers
- **Hybrid retrieval** — rank-bm25 alongside vector search
- **Eval** — ragas
- **Serving** — FastAPI + Uvicorn

## Setup

Requires Python ≥ 3.12.

```sh
uv venv
uv pip install -e ".[dev]"
cp .env.example .env       # fill in API keys
```

## Run

```sh
uvicorn src.agentic_rag.main:app --reload
```

## Develop

```sh
ruff check
mypy src
pytest
```

## Status

Research-grade. Built to compare agentic orchestration vs. classical RAG on hybrid retrieval and faithfulness metrics.
