import json
import logging
import math
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import pandas as pd

from app.rag_assistant import ZomatoRAGAssistant


ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "logs" / "predictions.jsonl"

ETA_MODEL = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
CANCELLATION_MODEL = joblib.load(
    ROOT / "models" / "cancellation_pipeline.joblib"
)

with open(ROOT / "models" / "cancellation_threshold.json") as f:
    CANCELLATION_THRESHOLD = json.load(f)["threshold"]

RAG = ZomatoRAGAssistant(str(ROOT / "data" / "help_center.json"))

VALID_CITIES = {"Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"}
VALID_WEATHER = {"clear", "heavy_rain", "rain"}
VALID_PAYMENT = {"card", "cod", "upi", "wallet"}

BASE_NUMERIC = [
    "items", "order_value_inr", "distance_km", "promo_used",
    "order_hour", "order_weekday", "is_weekend"
]

CANCELLATION_COLUMNS = BASE_NUMERIC + [
    "city", "weather", "payment_mode", "distance_band"
]

ETA_COLUMNS = [
    "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "promo_used",
    "order_hour", "order_weekday", "is_weekend",
    "city", "weather", "payment_mode", "distance_band"
]


def build_features(data, include_eta=False):
    required = [
        "items", "order_value_inr", "distance_km",
        "promo_used", "city", "weather", "payment_mode", "order_ts"
    ]

    if include_eta:
        required += ["prep_time_min", "rider_load"]

    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    for key in ["items", "order_value_inr", "distance_km", "promo_used"]:
        try:
            value = float(data[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be numeric")

        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")

        data[key] = value

    if data["items"] < 1 or data["order_value_inr"] < 0:
        raise ValueError("Items must be at least 1 and order value non-negative")

    if data["distance_km"] <= 0:
        raise ValueError("distance_km must be greater than zero")

    if data["promo_used"] not in (0, 1):
        raise ValueError("promo_used must be 0 or 1")

    if data["city"] not in VALID_CITIES:
        raise ValueError(f"city must be one of {sorted(VALID_CITIES)}")

    if data["weather"] not in VALID_WEATHER:
        raise ValueError(f"weather must be one of {sorted(VALID_WEATHER)}")

    if data["payment_mode"] not in VALID_PAYMENT:
        raise ValueError(f"payment_mode must be one of {sorted(VALID_PAYMENT)}")

    timestamp = pd.to_datetime(data["order_ts"], errors="coerce")

    if pd.isna(timestamp):
        raise ValueError("order_ts must be a valid date/time, preferably ISO 8601")

    distance = data["distance_km"]

    if distance <= 2:
        distance_band = "short"
    elif distance <= 5:
        distance_band = "medium"
    else:
        distance_band = "long"

    row = {
        "items": data["items"],
        "order_value_inr": data["order_value_inr"],
        "distance_km": distance,
        "promo_used": data["promo_used"],
        "order_hour": timestamp.hour,
        "order_weekday": timestamp.day_of_week,
        "is_weekend": float(timestamp.day_of_week in [5, 6]),
        "city": data["city"],
        "weather": data["weather"],
        "payment_mode": data["payment_mode"],
        "distance_band": distance_band,
    }

    if include_eta:
        for key in ["prep_time_min", "rider_load"]:
            try:
                value = float(data[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be numeric")

            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be a non-negative finite number")

            row[key] = value

    columns = ETA_COLUMNS if include_eta else CANCELLATION_COLUMNS
    return pd.DataFrame([row])[columns]


def write_log(endpoint, result, latency_ms):
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "latency_ms": round(latency_ms, 2),
        "result": result,
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class APIHandler(BaseHTTPRequestHandler):

    def send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {
                "status": "healthy",
                "models": {
                    "eta": "loaded",
                    "cancellation": "loaded",
                    "rag": "loaded",
                },
            })
        else:
            self.send_json(404, {"error": "Endpoint not found"})

    def do_POST(self):
        start = time.perf_counter()

        try:
            length = int(self.headers.get("Content-Length", 0))

            if length <= 0 or length > 100000:
                raise ValueError("Request body must be between 1 and 100000 bytes")

            data = json.loads(self.rfile.read(length))

            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")

            if self.path == "/predict/eta":
                features = build_features(data, include_eta=True)
                prediction = float(ETA_MODEL.predict(features)[0])

                result = {
                    "predicted_delivery_time_min": round(prediction, 2),
                    "unit": "minutes",
                }

            elif self.path == "/predict/cancellation":
                features = build_features(data)
                probability = float(
                    CANCELLATION_MODEL.predict_proba(features)[0][1]
                )

                result = {
                    "cancellation_probability": round(probability, 4),
                    "threshold": CANCELLATION_THRESHOLD,
                    "risk": (
                        "HIGH"
                        if probability >= CANCELLATION_THRESHOLD
                        else "LOW"
                    ),
                }

            elif self.path == "/support":
                question = data.get("question")

                if not isinstance(question, str) or not question.strip():
                    raise ValueError("A non-empty question is required")

                result = RAG.answer(question.strip())

            else:
                self.send_json(404, {"error": "Endpoint not found"})
                return

            latency = (time.perf_counter() - start) * 1000
            write_log(self.path, result, latency)

            self.send_json(200, {
                "success": True,
                "result": result,
                "latency_ms": round(latency, 2),
            })

        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.send_json(400, {"success": False, "error": str(error)})

        except Exception:
            logging.exception("API request failed")
            self.send_json(500, {
                "success": False,
                "error": "Internal server error",
            })

    def log_message(self, format, *args):
        logging.info("%s - %s", self.address_string(), format % args)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    server = ThreadingHTTPServer(("127.0.0.1", 8000), APIHandler)

    print("Zomato API running at http://127.0.0.1:8000")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping API...")
    finally:
        server.server_close()
