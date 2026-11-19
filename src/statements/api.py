"""FastAPI service. Run: uv run uvicorn statements.api:app --reload  (docs at /docs)."""

from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from statements import CATEGORIES, __version__
from statements.categorise.service import build_categoriser, categorise, make_llm

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["model"] = build_categoriser(llm=make_llm())
    yield
    STATE.clear()


app = FastAPI(title="Statement categoriser", version=__version__, lifespan=lifespan)


class Transaction(BaseModel):
    description: str = Field(min_length=1, max_length=200, examples=["GRAB* FOOD KL"])
    amount: float = Field(ge=0, examples=[23.5])
    direction: Literal["DR", "CR"] = Field("DR", description="DR = money out, CR = money in")


class CategoriseRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=5000)


class Categorised(Transaction):
    category: str
    source: Literal["rules", "model", "llm"]


class CategoriseResponse(BaseModel):
    results: list[Categorised]


@app.get("/health")
def health() -> dict:
    model = STATE.get("model")
    return {"status": "ok", "llm": model is not None and model.llm is not None}


@app.get("/categories")
def categories() -> list[str]:
    return CATEGORIES


@app.post("/categorise")
def post_categorise(req: CategoriseRequest) -> CategoriseResponse:
    df = pd.DataFrame([t.model_dump() for t in req.transactions])
    out = categorise(STATE["model"], df)
    return CategoriseResponse(results=out.to_dict(orient="records"))
