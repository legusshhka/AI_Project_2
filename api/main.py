import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

from contextlib import asynccontextmanager
import time
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import PipeMatcherBundle

BUNDLE: PipeMatcherBundle | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global BUNDLE
    BUNDLE = PipeMatcherBundle(artifacts_dir="artifacts")
    yield
    BUNDLE = None


app = FastAPI(
    title="Pipe Matcher MVP API",
    version="lgbm_ranker_v2",
    lifespan=lifespan,
)


class MatchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Текстовое описание трубы")
    top_k: int = Field(5, ge=1, le=20)
    with_comparisons: bool = True


class BatchMatchRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1, max_length=200)
    top_k: int = Field(5, ge=1, le=20)
    with_comparisons: bool = False


class CandidateOut(BaseModel):
    rank: int
    catalog_id: int
    score: float
    a_raw: str
    warnings: list[str]


class MatchResponse(BaseModel):
    query: str
    model_version: str
    latency_ms: float
    parsed: dict
    candidates: list[CandidateOut]


def _run_match(query: str, top_k: int, with_comparisons: bool) -> MatchResponse:
    assert BUNDLE is not None
    t0 = time.perf_counter()
    q_attr, candidates = BUNDLE.predict(
        query, top_k=top_k, with_comparisons=with_comparisons
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    return MatchResponse(
        query=query,
        model_version=BUNDLE.model_version,
        latency_ms=round(latency_ms, 2),
        parsed={
            "diameter_mm": q_attr.diameter_mm,
            "wall_mm": q_attr.wall_mm,
            "pipe_type": q_attr.pipe_type,
            "strength_grade": q_attr.strength_grade,
            "coating": q_attr.coating,
            "standards": list(q_attr.standards),
        },
        candidates=[
            CandidateOut(
                rank=c.rank,
                catalog_id=c.catalog_id,
                score=round(c.score, 4),
                a_raw=c.a_raw,
                warnings=c.warnings,
            )
            for c in candidates
        ],
    )


@app.get("/health")
def health() -> dict:
    assert BUNDLE is not None
    return {
        "status": "ok",
        "model_version": BUNDLE.model_version,
        "catalog_size": len(BUNDLE.catalog_df),
    }


@app.post("/match", response_model=MatchResponse)
def match_pipe(req: MatchRequest) -> MatchResponse:
    return _run_match(req.query, req.top_k, req.with_comparisons)


@app.post("/batch_match", response_model=list[MatchResponse])
def batch_match_pipe(req: BatchMatchRequest) -> list[MatchResponse]:
    return [_run_match(q, req.top_k, req.with_comparisons) for q in req.queries]