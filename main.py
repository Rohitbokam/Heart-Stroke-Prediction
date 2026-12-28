"""Educational API: accepts named artificial examples only."""
from functools import lru_cache
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict
from experiment import run_experiment

app = FastAPI(title="Synthetic classification demonstration")


@lru_cache(maxsize=1)
def report():
    return run_experiment()


class ExampleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    example: Literal["A", "B", "C"]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return {"notice": report()["notice"], "results": report()["results"]}


@app.post("/predict")
def predict(request: ExampleRequest):
    item = report()["examples"][request.example]
    return {"example": request.example, "label": item["label"], "notice": report()["notice"]}
