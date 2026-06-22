"""
FastAPI Real-Time Inference Service
=====================================
Endpoints:
  POST /predict/{topic}   — Real-time prediction from Kafka message
  POST /predict/batch     — Batch inference
  GET  /health            — Health check
  GET  /models            — Model registry listing
  GET  /metrics           — Current endpoint metrics
  GET  /shadow/report     — Shadow mode comparison report

Run:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, HTTPException, Path as FPath
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import time
import logging

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Real-Time Streaming Prediction API",
    description="Event-driven ML inference with SageMaker + Shadow Mode",
    version="1.0.0"
)

_registry  = None
_endpoints = {}
_shadow    = {}
_metrics   = None
_start_ts  = time.time()


class PredictRequest(BaseModel):
    message_id: str
    topic: str
    payload: Dict[str, Any]
    is_shadow: bool = False
    model_version: str = "v1.0"


class PredictResponse(BaseModel):
    message_id: str
    topic: str
    model_version: str
    prediction: Any
    probability: Optional[float] = None
    latency_ms: float
    is_shadow: bool


class BatchPredictRequest(BaseModel):
    messages: List[PredictRequest] = Field(..., max_length=1000)


@app.on_event("startup")
def startup():
    global _registry, _endpoints, _shadow, _metrics
    from src.model_registry import ModelRegistry
    from src.sagemaker_endpoint import SageMakerEndpoint
    from src.shadow_mode import ShadowModeFramework
    from src.grafana_metrics import GrafanaMetricsCollector

    logger.info("Training models...")
    _registry = ModelRegistry.build_and_train()

    for topic in ["user-events", "fraud-signals", "demand-forecast"]:
        _endpoints[topic] = SageMakerEndpoint(
            endpoint_name=f"{topic}-endpoint",
            registry=_registry,
            topic=topic
        )
        _shadow[topic] = ShadowModeFramework(topic=topic)

    _metrics = GrafanaMetricsCollector()
    logger.info("All endpoints ready.")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "uptime_s": round(time.time() - _start_ts, 1),
        "endpoints": list(_endpoints.keys()),
        "models_ready": _registry is not None
    }


@app.get("/models")
def list_models():
    if not _registry:
        raise HTTPException(503, "Registry not ready")
    return _registry.list_models()


@app.get("/metrics")
def get_metrics():
    if not _endpoints:
        raise HTTPException(503, "Endpoints not ready")
    return {
        topic: ep.get_metrics().to_dict()
        for topic, ep in _endpoints.items()
    }


@app.get("/shadow/report")
def shadow_report():
    if not _shadow:
        raise HTTPException(503, "Shadow framework not ready")
    reports = {}
    for topic, sm in _shadow.items():
        r = sm.generate_report()
        reports[topic] = r.to_dict() if r else {"status": "no_data"}
    return reports


@app.post("/predict/{topic}", response_model=PredictResponse)
def predict(topic: str, req: PredictRequest):
    if topic not in _endpoints:
        raise HTTPException(404, f"No endpoint for topic: {topic}")

    msg_dict = {
        "message_id": req.message_id,
        "payload":    req.payload,
        "is_shadow":  req.is_shadow,
        "model_version": req.model_version,
    }

    result = _endpoints[topic].invoke(msg_dict)
    if result is None:
        raise HTTPException(500, "Inference failed")

    _metrics.record_inference(result, topic, "shadow" if req.is_shadow else "production")

    # Shadow pairing — run production result through shadow framework
    if not req.is_shadow:
        shadow_req = {**msg_dict, "is_shadow": True, "model_version": "v2.0-shadow"}
        shadow_result = _endpoints[topic].invoke(shadow_req)
        _shadow[topic].record(result, shadow_result)

    return PredictResponse(
        message_id=result.message_id,
        topic=result.topic,
        model_version=result.model_version,
        prediction=result.prediction,
        probability=result.probability,
        latency_ms=result.latency_ms,
        is_shadow=result.is_shadow
    )


@app.post("/predict/batch")
def predict_batch(req: BatchPredictRequest):
    results = []
    for msg in req.messages:
        try:
            r = predict(msg.topic, msg)
            results.append(r)
        except Exception as e:
            results.append({"error": str(e), "message_id": msg.message_id})
    return {"total": len(results), "results": results}
