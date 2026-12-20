# Zomato Order Intelligence Platform

An end-to-end data science and machine learning capstone project covering order data preparation, predictive modelling, customer analytics, restaurant recommendations, retrieval-based customer support, and API deployment.

All project datasets are synthetic and generated using `data/generate_data.py` with seed `2026`.

## Project Overview

| Part | Area | Implementation |
|---|---|---|
| A | Data Engineering and EDA | Data cleaning, validation, merging, statistical analysis and hypothesis testing |
| B | Predictive Modelling | Delivery ETA regression and cancellation-risk classification |
| C | Customer and Restaurant Analytics | Customer segmentation, anomaly detection and restaurant recommendations |
| D | RAG Customer Support | TF-IDF document retrieval, query expansion and retrieval evaluation |
| E | Serving and MLOps | FastAPI endpoints, input validation, logging and automated release tests |

## Repository Structure

```text
.
├── app/                  # FastAPI application and RAG assistant
├── data/                 # Synthetic datasets and data generator
├── guardrails/           # Input validation and guardrails
├── logs/                 # Application log directory
├── models/               # Saved machine learning models
├── outputs/              # Generated predictions and evaluation outputs
├── prompts/              # RAG documentation
├── reports/              # Part A–E technical reports
├── scripts/              # Data science and modelling scripts
├── src/                  # Reusable data processing modules
├── tests/                # API and release-gate tests
├── Dockerfile
├── requirements.txt
└── README.md
```

## Technology Stack

- Python 3.12
- pandas and NumPy
- scikit-learn
- SciPy
- Matplotlib and Seaborn
- FastAPI and Pydantic
- Uvicorn
- pytest
- Joblib

## Dataset Overview

The synthetic data generator creates the following datasets:

| File | Description |
|---|---|
| `orders.csv` | Deliberately imperfect order records |
| `customers.csv` | Customer behavioural attributes |
| `restaurants.csv` | Restaurant details and cuisine information |
| `interactions.csv` | User-restaurant ratings |
| `tickets.csv` | Customer support tickets |
| `help_center.json` | Help-centre policy documents |
| `golden_set.json` | Questions and expected policy document IDs |
| `anomaly_truth.csv` | Ground-truth identifiers for injected anomalies |

The raw orders dataset contains 12,400 rows, including 400 duplicate records. It includes deliberately introduced data-quality issues such as inconsistent date formats, missing values, invalid values and inconsistent city names.

## Part A – Data Engineering and Exploratory Analysis

Implemented in:

- `scripts/partA_clean_and_audit.py`
- `scripts/partA_merge_numpy.py`
- `scripts/partA_eda_tests.py`

Work includes:

- Data-quality inspection and cleaning.
- Duplicate removal and invalid-value handling.
- Missing-value treatment and imputation.
- Train/test data preparation.
- Data merging using pandas and NumPy.
- Exploratory data analysis.
- Correlation analysis and hypothesis testing.

Report: `reports/partA_data_audit.md`

## Part B – Predictive Modelling

Implemented in:

- `scripts/partB_eta_model.py`
- `scripts/partB_eta_tuning.py`
- `scripts/partB_save_eta_model.py`
- `scripts/partB_cancellation_model.py`
- `scripts/partB_random_forest.py`
- `scripts/partB_cancellation_threshold.py`
- `scripts/partB_cancellation_tree.py`

Work includes:

- Delivery-time prediction using regression models.
- ETA model tuning and evaluation.
- Cancellation-risk classification.
- Random Forest evaluation.
- Decision-tree modelling and pruning.
- Classification threshold analysis.
- Saved model pipelines for API inference.

Reports:

- `reports/partB_eta_model.md`
- `reports/partB_cancellation_model.md`

## Part C – Customer and Restaurant Analytics

Implemented in:

- `scripts/partC_customer_segmentation.py`
- `scripts/partC_anomaly_detection.py`
- `scripts/partC_restaurant_recommender.py`

Work includes:

- K-Means customer segmentation.
- Customer segment profiling.
- Isolation Forest-based anomaly detection.
- Restaurant recommendation using customer-restaurant interactions.

Reports:

- `reports/partC_customer_segmentation.md`
- `reports/partC_anomaly_detection.md`
- `reports/partC_restaurant_recommender.md`

## Part D – Retrieval-Augmented Customer Support

Implemented in:

- `app/rag_assistant.py`
- `scripts/partD_rag_evaluation.py`

The current implementation uses an extractive, TF-IDF-based retrieval approach rather than an LLM-based generative model.

Features include:

- TF-IDF document vectorization.
- Unigram and bigram features.
- Query expansion for common customer expressions.
- Cosine similarity-based document ranking.
- Top-3 document retrieval.
- Similarity threshold-based fallback responses.
- Source document identification.

Evaluation metrics:

- Top-1 accuracy.
- Recall@3.
- Mean Reciprocal Rank (MRR@3).

Documentation: `prompts/rag_prompts.md`

Evaluation output: `outputs/rag_evaluation_results.json`

Report: `reports/partD_rag_assistant.md`

## Part E – API Serving and MLOps

Main application: `app/main.py`

Supporting modules:

- `app/api.py`
- `guardrails/input_guard.py`

Implemented API capabilities:

- Health and application information endpoints.
- Delivery ETA prediction.
- Cancellation-risk prediction.
- Customer support question answering.
- Request validation and input guardrails.
- Basic PII masking in application logs.
- Prediction and request logging.

Automated tests:

- `tests/test_api.py`
- `tests/test_release_gates.py`

The project also includes a Dockerfile for containerization. Docker image build and runtime verification should be performed in an environment with Docker installed.

Report: `reports/partE_serving_mlops_responsible_ai.md`

## Setup

Clone the repository:

```bash
git clone https://github.com/ak76645/zomato-order-intelligence-platform.git
cd zomato-order-intelligence-platform
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Generate Data

From the repository root:

```bash
python data/generate_data.py
```

This generates the synthetic CSV and JSON datasets.

## Run the Project

Run the Part A scripts in order:

```bash
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partA_merge_numpy.py
PYTHONPATH=. python scripts/partA_eda_tests.py
```

Run the Part B, C and D scripts individually as needed:

```bash
PYTHONPATH=. python scripts/partB_eta_model.py
PYTHONPATH=. python scripts/partB_cancellation_model.py
PYTHONPATH=. python scripts/partC_customer_segmentation.py
PYTHONPATH=. python scripts/partC_anomaly_detection.py
PYTHONPATH=. python scripts/partC_restaurant_recommender.py
PYTHONPATH=. python scripts/partD_rag_evaluation.py
```

Some scripts depend on generated datasets or outputs from earlier stages. Run the relevant preceding stages before executing them.

## Run the API

Start the FastAPI application from the repository root:

```bash
PYTHONPATH=. uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Useful endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /` | Application root |
| `GET /health` | Health check |
| `GET /info` | Application information |
| `POST /predict/eta` | Delivery ETA prediction |
| `POST /predict/cancel-risk` | Cancellation-risk prediction |
| `POST /support/ask` | Customer support question answering |

Interactive API documentation:

`http://127.0.0.1:8000/docs`

## Run Tests

With the virtual environment activated:

```bash
python -m pytest -q
```

Check installed dependency consistency:

```bash
python -m pip check
```

## Saved Models and Outputs

- `models/`: Saved machine learning pipelines and threshold configuration.
- `outputs/`: Generated predictions, recommendations, segmentation results and RAG evaluation results.
- `reports/`: Technical reports for the five project parts.
- `logs/`: Application logging directory.

## Limitations and Future Improvements

- Datasets are synthetic and do not represent actual Zomato production data.
- The customer support assistant uses TF-IDF retrieval, not a generative LLM.
- Recommendation and predictive model quality depend on the generated dataset.
- Advanced semantic retrieval, production-grade monitoring, model drift detection, fairness analysis and load testing are potential future improvements.
- Docker runtime verification requires a Docker-enabled environment.

## Reproducibility

The data generator uses a fixed random seed (`2026`) to support repeatable dataset generation. Model outputs and evaluation results are stored in the repository where generated and committed.

## Repository

[Zomato Order Intelligence Platform – GitHub](https://github.com/ak76645/zomato-order-intelligence-platform)
