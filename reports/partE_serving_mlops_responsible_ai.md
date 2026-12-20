# Part E: Model Serving, MLOps and Responsible AI

## 1. API Serving

Implemented a lightweight REST API using Python's standard-library
`http.server` module. The service runs locally on port 8000 and loads
the trained model pipelines and RAG assistant at startup.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Check API and model availability |
| POST | /predict/eta | Predict delivery time in minutes |
| POST | /predict/cancellation | Estimate cancellation probability and risk |
| POST | /support | Answer customer policy questions using RAG |

## 2. Model Integration

The API loads the following artifacts:

- `models/eta_pipeline.joblib`
- `models/cancellation_pipeline.joblib`
- `models/cancellation_threshold.json`
- `data/help_center.json` through the RAG assistant

The ETA endpoint uses the saved preprocessing and Lasso regression
pipeline. The cancellation endpoint uses the saved classification
pipeline and its training-selected probability threshold of 0.80.

The support endpoint uses the TF-IDF retrieval-based assistant
implemented in Part D.

## 3. Input Validation

The API validates required fields, numeric values, finite values,
positive distance, supported city/weather/payment categories,
promotion flags, and date/time input.

Invalid requests return HTTP 400 with an explanatory error.
Unknown endpoints return HTTP 404. Unexpected server errors return
HTTP 500 without exposing internal exception details to the client.

Feature engineering derives order hour, weekday, weekend status,
and distance band from request data.

## 4. Health Checks and Monitoring

The `/health` endpoint confirms that the ETA, cancellation, and RAG
components are loaded.

Successful prediction and support requests are recorded in
`logs/predictions.jsonl`, including:

- UTC timestamp
- Endpoint
- Request latency in milliseconds
- Result returned by the service

The request payload itself is not written to the prediction log.
Generated logs are excluded from Git.

## 5. Smoke Test Results

The local API was started successfully and all endpoints were tested.

| Test | Result |
|---|---|
| GET /health | Passed: all three components loaded |
| POST /predict/eta | Passed: 49.25 minutes |
| POST /predict/cancellation | Passed: probability 0.2919, LOW risk |
| POST /support | Passed: retrieved policy ZPOL-RF-01 |
| Prediction logging | Passed: all three requests recorded |

Observed response latencies during these sample tests:

- ETA: 13.57 ms
- Cancellation: 5.12 ms
- RAG support: 0.59 ms

These are individual local test observations, not benchmark or
production latency guarantees.

## 6. MLOps Considerations

- Model artifacts are loaded at service startup.
- Trained pipelines are reused for inference.
- Prediction latency and results are logged.
- Model files and generated logs are excluded from source control.
- The API uses consistent feature derivation and input validation.
- Health checks provide a basic service availability check.

## 7. Responsible AI and Limitations

The project uses synthetic data. Its model results should not be
interpreted as evidence of real-world Zomato performance.

Cancellation predictions are estimates, not proof that a customer
will cancel. Automated decisions should be reviewed by humans,
especially where they could affect customers or delivery partners.

Potential limitations include:

- Synthetic data may not represent real customer behaviour.
- Model performance can change across cities, weather conditions,
  customer groups, and time periods.
- The anomaly detector and recommender have evaluation limitations
  documented in Part C.
- The RAG assistant retrieves from a limited policy document set.
- The API currently has no authentication, authorization, rate
  limiting, HTTPS termination, or production deployment configuration.
- No automated data-drift or model-drift alerting is implemented.

A production deployment would require security controls, access
management, monitoring, drift evaluation, representative real-world
validation, and human oversight.

## 8. Conclusion

A local model-serving API was implemented to expose ETA prediction,
cancellation-risk estimation, and customer support retrieval.
Health checks, input validation, latency measurement, and JSONL
prediction logging provide a foundation for further MLOps work.
