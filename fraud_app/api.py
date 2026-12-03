"""FastAPI service: HTTP endpoints around PredictionService.

Run locally:  uvicorn fraud_app.api:app --reload
Then open http://127.0.0.1:8000/docs for an interactive page where every
endpoint can be tried from the browser.

Design decisions:
- create_app() is a factory so tests can build an app around a stand-in
  service; the module-level `app` is what uvicorn and Docker use.
- Models load at startup (lifespan), not at import time, so importing this
  file is cheap and a missing model file fails loudly when the server starts.
- Handlers are plain `def`, not `async def`: scoring is CPU work, and FastAPI
  runs plain functions in a worker thread so one slow request does not
  freeze the others.
- Bad transactions and impossible option combinations return HTTP 422 with a
  readable message; the model is never asked to score garbage.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from fraud_app import config
from fraud_app.logging_utils import setup_logging
from fraud_app.schemas import (
    BatchOut,
    BatchRequest,
    HealthOut,
    ModelInfoOut,
    PredictionOut,
    PredictRequest,
    PresetsOut,
)
from fraud_app.service import PredictionService, ServiceError
from fraud_app.validation import InvalidTransactionError

logger = logging.getLogger(__name__)

DESCRIPTION = """
Scores bank transactions for fraud. Trained on the simulated PaySim dataset,
so treat results as a demonstration, not a production fraud system.

* `score` ranks how fraud-like a transaction is (0-1); it is not a literal probability.
* An **alert** is raised when the score reaches the threshold. Pick a
  `sensitivity` preset (see `/presets`) or give your own `threshold`.
"""


def create_app(service: PredictionService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging()
        app.state.service = service or PredictionService.from_artifacts()
        yield

    app = FastAPI(
        title="Fraud Detection API",
        version=config.API_VERSION,
        description=DESCRIPTION,
        lifespan=lifespan,
    )

    @app.exception_handler(InvalidTransactionError)
    @app.exception_handler(ServiceError)
    async def bad_request_handler(request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    def svc(request: Request) -> PredictionService:
        return request.app.state.service

    @app.get("/health", response_model=HealthOut, tags=["info"])
    def health(request: Request):
        s = svc(request)
        return {"status": "ok", "models_loaded": s.models_loaded, "default_model": s.default_model}

    @app.get("/models", response_model=list[ModelInfoOut], tags=["info"])
    def models(request: Request):
        return svc(request).models_info()

    @app.get("/presets", response_model=PresetsOut, tags=["info"])
    def presets(request: Request):
        return {"default": config.DEFAULT_PRESET, "presets": svc(request).presets}

    @app.post("/predict", response_model=PredictionOut, tags=["predict"])
    def predict(body: PredictRequest, request: Request):
        return svc(request).predict(
            body.transaction.model_dump(), body.model, body.sensitivity, body.threshold
        )

    @app.post("/predict/batch", response_model=BatchOut, tags=["predict"])
    def predict_batch(body: BatchRequest, request: Request):
        return svc(request).predict_many(
            [t.model_dump() for t in body.transactions], body.model, body.sensitivity, body.threshold
        )

    return app


app = create_app()