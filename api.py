"""Run locally with python -m uvicorn api:app."""
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import joblib
from fastapi import Body, FastAPI, HTTPException, Query, Request

from predict import predict

ROOT = Path(__file__).resolve().parent
EXAMPLE = json.loads((ROOT / "example.json").read_text())


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = joblib.load(ROOT / "artifacts" / "model.joblib")
    yield


app = FastAPI(title="Set E · Bank Marketing", version="1.0", lifespan=lifespan)


@app.post("/predict")
def score(
    request: Request,
    record: Annotated[dict[str, Any], Body(openapi_examples={"customer": {"value": EXAMPLE}})],
    threshold: Annotated[float, Query(ge=0, le=1)] = 0.5,
):
    """Return the estimated subscription probability and a yes/no decision."""
    try:
        return predict(record, request.app.state.pipeline, threshold)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
