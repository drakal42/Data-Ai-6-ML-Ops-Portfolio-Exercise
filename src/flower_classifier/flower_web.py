"""FastAPI web app: upload a flower photo and get the predicted flower type.

Endpoints:

* ``GET /`` - upload page
* ``POST /api/v1/predict`` - JSON prediction for an uploaded image (form field ``file``)
* ``GET /api/v1/model`` - which model is served: version, classes, input size, test metrics
* ``GET /health`` - health check for Docker and the cloud platform

The model is loaded once at startup, from paths in ``conf/web/default.yaml`` that can be
overridden with environment variables. A new model is deployed by changing configuration,
not code, and the app refuses to start when the model is missing or broken.

Usage::

    python -m flower_classifier.flower_web
    uvicorn flower_classifier.flower_web:app --host 0.0.0.0 --port 8000
"""

import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel

from flower_classifier.predict import FlowerPredictor, InvalidImageError

log = logging.getLogger(__name__)

DEFAULT_CONFIG = "conf/web/default.yaml"
STATIC_DIR = Path(__file__).parent / "static"


class ClassProbability(BaseModel):
    """One class with its predicted probability."""

    label: str
    probability: float


class PredictionResponse(BaseModel):
    """Result of ``POST /api/v1/predict``."""

    label: str
    probability: float
    top_k: list[ClassProbability]
    model_version: str
    latency_ms: float


def load_settings(config_path: str | Path | None = None) -> DictConfig:
    """Read the web configuration and resolve environment variables.

    Args:
        config_path: YAML file; defaults to ``$WEB_CONFIG`` or ``conf/web/default.yaml``.

    Returns:
        The resolved configuration.
    """
    cfg = OmegaConf.load(config_path or os.environ.get("WEB_CONFIG", DEFAULT_CONFIG))
    OmegaConf.resolve(cfg)
    return cfg


def default_predictor(cfg: DictConfig) -> FlowerPredictor:
    """Load the predictor from the paths in the configuration."""
    return FlowerPredictor.from_files(cfg.model_path, cfg.class_names_path, cfg.metrics_path,
                                      str(cfg.model_version))


def create_app(config_path: str | Path | None = None,
               predictor_factory: Callable[[DictConfig], FlowerPredictor] = default_predictor) -> FastAPI:
    """Build the FastAPI app.

    Args:
        config_path: Web configuration file (see :func:`load_settings`).
        predictor_factory: Creates the predictor at startup; tests can pass their own.

    Returns:
        The app. The model is loaded when the app starts, not when this function runs.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = load_settings(config_path)
        app.state.settings = cfg
        app.state.predictor = predictor_factory(cfg)
        yield

    app = FastAPI(title="Flower classifier", version="1.0.0", lifespan=lifespan,
                  description="Upload a flower photo; the model predicts daisy, dandelion, roses, "
                              "sunflowers or tulips.")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the upload page."""
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health(request: Request) -> dict:
        """Report that the app is up and a model is loaded."""
        return {"status": "ok", "model_version": request.app.state.predictor.info.get("version")}

    @app.get("/api/v1/model")
    def model_info(request: Request) -> dict:
        """Describe the model that is being served."""
        predictor = request.app.state.predictor
        return {**predictor.info, "classes": predictor.class_names,
                "input_size": list(predictor.image_size)}

    @app.post("/api/v1/predict")
    def predict(request: Request, file: Annotated[UploadFile, File()]) -> PredictionResponse:
        """Classify an uploaded image.

        Runs in FastAPI's thread pool (a plain ``def``), so a slow prediction does not block
        other requests.
        """
        cfg, predictor = request.app.state.settings, request.app.state.predictor
        if not (file.content_type or "").startswith("image/"):
            raise HTTPException(415, f"Expected an image, got {file.content_type!r}")
        max_bytes = int(float(cfg.max_upload_mb) * 1024 * 1024)
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"Image is larger than {cfg.max_upload_mb} MB")

        start = time.perf_counter()
        try:
            top_k = predictor.predict(data, top_k=int(cfg.top_k))
        except InvalidImageError as e:
            raise HTTPException(400, str(e)) from e
        latency_ms = (time.perf_counter() - start) * 1000
        log.info("%s -> %s (%.3f) in %.0f ms", file.filename, top_k[0]["label"],
                 top_k[0]["probability"], latency_ms)
        return PredictionResponse(label=top_k[0]["label"], probability=top_k[0]["probability"],
                                  top_k=top_k, model_version=str(predictor.info.get("version", "")),
                                  latency_ms=round(latency_ms, 1))

    return app


app = create_app()


def main() -> None:
    """Run the app with uvicorn on the host and port from the configuration."""
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_settings()
    uvicorn.run(app, host=cfg.host, port=int(cfg.port))


if __name__ == "__main__":
    main()
