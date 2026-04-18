from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from ..graph import pipeline
from ..state import AgentState

load_dotenv()


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(title="Agentic RAG API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://chintamani.dev"],
    allow_methods=["POST", "OPTIONS"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    reasoning_trace: str
    retrieved_docs: list[dict]
    retry_count: int
    verified: bool


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    initial = AgentState(query=req.query.strip())
    result: AgentState = await asyncio.to_thread(pipeline.invoke, initial)

    return QueryResponse(
        answer=result.final_answer or result.draft_answer,
        reasoning_trace=result.reasoning_trace,
        retrieved_docs=[
            {"id": d.id, "title": d.title, "score": round(d.score, 4)}
            for d in result.retrieved_docs
        ],
        retry_count=result.retry_count,
        verified=bool(result.verification and result.verification.passed),
    )


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
