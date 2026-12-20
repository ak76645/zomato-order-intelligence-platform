
import time
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.api import (
    ETA_MODEL,
    CANCELLATION_MODEL,
    CANCELLATION_THRESHOLD,
    RAG,
    build_features,
    write_log,
)
from guardrails.input_guard import validate_query, mask_pii


app = FastAPI(
    title="Zomato Order Intelligence API",
    description="ETA prediction, cancellation risk prediction and customer support.",
    version="1.0.0",
)


class OrderRequest(BaseModel):
    items: float = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    promo_used: float = Field(ge=0, le=1)
    city: str
    weather: str
    payment_mode: str
    order_ts: str


class ETARequest(OrderRequest):
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)


class SupportRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    customer_id: Optional[str] = None


@app.get("/")
def root():
    return {
        "message": "Zomato Order Intelligence API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "eta_model_loaded": ETA_MODEL is not None,
        "cancellation_model_loaded": CANCELLATION_MODEL is not None,
        "support_system_loaded": RAG is not None,
    }


@app.get("/info")
def info():
    return {
        "project": "Zomato Order Intelligence Platform",
        "models": ["ETA prediction", "Cancellation risk"],
        "support": "TF-IDF retrieval-based assistant",
        "cancellation_threshold": CANCELLATION_THRESHOLD,
    }


@app.post("/predict/eta")
def predict_eta(request: ETARequest):
    start = time.perf_counter()

    try:
        data = request.model_dump()
        features = build_features(data, include_eta=True)
        prediction = float(ETA_MODEL.predict(features)[0])

        latency = (time.perf_counter() - start) * 1000

        result = {
            "predicted_eta_minutes": round(prediction, 2),
            "status": "success",
        }

        write_log("predict_eta", result, latency)
        return result

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=500, detail="ETA prediction failed")


@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: OrderRequest):
    start = time.perf_counter()

    try:
        data = request.model_dump()
        features = build_features(data, include_eta=False)

        probability = float(
            CANCELLATION_MODEL.predict_proba(features)[0][1]
        )

        risk = (
            "HIGH"
            if probability >= CANCELLATION_THRESHOLD
            else "LOW"
        )

        latency = (time.perf_counter() - start) * 1000

        result = {
            "cancellation_probability": round(probability, 4),
            "risk_level": risk,
            "threshold": CANCELLATION_THRESHOLD,
            "status": "success",
        }

        write_log("predict_cancel_risk", result, latency)
        return result

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Cancellation prediction failed",
        )


@app.post("/support/ask")
def support_ask(request: SupportRequest):
    start = time.perf_counter()

    valid, reason = validate_query(request.query)

    if not valid:
        raise HTTPException(status_code=400, detail=reason)

    try:
        answer = RAG.answer(request.query)

        latency = (time.perf_counter() - start) * 1000

        result = {
            "answer": answer,
            "status": "success",
        }

        # Do not store the original query or customer ID in the log.
        safe_result = {
            "answer": mask_pii(str(answer))[:1000],
            "query": mask_pii(request.query),
            "status": "success",
        }

        write_log("support_ask", safe_result, latency)
        return result

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Support request failed",
        )
