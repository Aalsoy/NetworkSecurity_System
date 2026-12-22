# Phishing URL Detection — End-to-End MLOps Pipeline

An end-to-end machine learning pipeline and FastAPI inference service for classifying **phishing vs. legitimate URLs** using 30 URL, domain, and HTML/JavaScript indicator features (`11,055` samples).

Built with reproducible stratified cross-validation, schema & KS-test data drift validation, MLflow experiment tracking, optional MongoDB/S3 integration, containerized serving, and automated GitHub Actions CI.

---

## Architecture

```mermaid
flowchart LR
    A["Data Source<br/>(MongoDB or Local CSV)"] --> B["Data Ingestion<br/>(Stratified 80/20 Split)"]
    B --> C["Data Validation<br/>(Schema + KS Drift Test)"]
    C --> D["Data Transformation<br/>(SimpleImputer: most_frequent)"]
    D --> E["Model Trainer<br/>(6 Classifiers, Stratified 3-Fold CV)"]
    E --> F["MLflow Tracking<br/>(Remote DagsHub / Local SQLite)"]
    E --> G["final_model/<br/>(model.pkl, preprocessor.pkl, model_report.json)"]
    G --> H["FastAPI Service<br/>(UI, /predict, /predict/batch, /health)"]
```

---

## Model Benchmark Results

Evaluated on a **stratified 80/20 split** (`8,844` train / `2,211` test) from `Network_Data/phisingData.csv`.  
Best model is selected strictly by **3-fold stratified cross-validated F1 score** (`cv_f1`) to avoid overfitting to the holdout test set.

| Model | Best Params | CV F1 | Test F1 | Test Precision | Test Recall | Test Accuracy | Test ROC-AUC | Test PR-AUC |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Extra Trees** ⭐ | `max_depth=20, n_estimators=200` | **0.9732** | **0.9794** | **0.9720** | **0.9870** | **0.9769** | **0.9983** | **0.9986** |
| Gradient Boosting | `lr=0.1, max_depth=5, n_estimators=200` | 0.9720 | 0.9754 | 0.9688 | 0.9821 | 0.9724 | 0.9971 | 0.9977 |
| Random Forest | `max_depth=None, n_estimators=200` | 0.9719 | 0.9770 | 0.9711 | 0.9829 | 0.9742 | 0.9978 | 0.9982 |
| Decision Tree | `criterion=entropy, max_depth=None` | 0.9603 | 0.9770 | 0.9711 | 0.9829 | 0.9742 | 0.9830 | 0.9758 |
| AdaBoost | `lr=1.0, n_estimators=100` | 0.9400 | 0.9415 | 0.9295 | 0.9537 | 0.9340 | 0.9876 | 0.9900 |
| Logistic Regression | `C=0.1` | 0.9363 | 0.9404 | 0.9267 | 0.9545 | 0.9326 | 0.9806 | 0.9841 |

> Full machine-readable results are generated at `final_model/model_report.json` and exposed at `GET /model-info`.  
> Generalization gap (`train_f1 - test_f1`) for Extra Trees: **`0.0114`**.

---

## Quickstart

### 1. Setup

```bash
git clone https://github.com/Aalsoy/NetworkSecurity_System.git
cd NetworkSecurity_System

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements-dev.txt
cp .env.example .env  # Optional: works out of the box with local CSV & SQLite MLflow
```

### 2. Train the Pipeline

```bash
python main.py
```

By default (`DATA_SOURCE=auto`), ingestion uses MongoDB if `MONGO_DB_URL` is configured and reachable, otherwise falls back cleanly to `Network_Data/phisingData.csv`.

### 3. Run the FastAPI Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

- Web UI: `http://localhost:8000/`
- Interactive OpenAPI Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`
- Model Metrics: `http://localhost:8000/model-info`

### 4. Batch CLI Prediction

```bash
python -m network_security.pipeline.batch_prediction valid_data/test.csv prediction_output/batch_predictions.csv
```

### 5. Run with Docker

```bash
docker build -t network-security-api .
docker run -p 8000:8000 network-security-api
```

---

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Web dashboard showing active model metrics and batch CSV upload form |
| `GET` | `/health` | Service liveness and model load status |
| `GET` | `/model-info` | Full cross-validation and test benchmark report |
| `POST` | `/predict` | Single-record JSON inference returning label and class probabilities |
| `POST` | `/predict/batch?format=html\|json\|csv` | In-memory batch CSV scoring with HTML report, JSON, or downloadable CSV |
| `POST` | `/train` | Triggers background retraining and hot-reloads artifacts on completion (`202 Accepted`) |

Example single prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "having_IP_Address": -1, "URL_Length": 1, "Shortining_Service": 1,
      "having_At_Symbol": 1, "double_slash_redirecting": -1, "Prefix_Suffix": -1,
      "having_Sub_Domain": -1, "SSLfinal_State": -1, "Domain_registeration_length": -1,
      "Favicon": 1, "port": 1, "HTTPS_token": -1, "Request_URL": 1,
      "URL_of_Anchor": -1, "Links_in_tags": 1, "SFH": -1,
      "Submitting_to_email": -1, "Abnormal_URL": -1, "Redirect": 0,
      "on_mouseover": 1, "RightClick": 1, "popUpWidnow": 1, "Iframe": 1,
      "age_of_domain": -1, "DNSRecord": -1, "web_traffic": -1,
      "Page_Rank": -1, "Google_Index": 1, "Links_pointing_to_page": 1,
      "Statistical_report": -1
    }
  }'
```

---

## Testing & Linting

```bash
ruff check .
pytest --cov=network_security --cov=app --cov-report=term-missing
```

GitHub Actions (`.github/workflows/main.yml`) automatically runs `ruff`, `pytest`, Docker image build, and a live `/health` container smoke test on every push and pull request.

---

## Project Structure

```text
├── .github/workflows/main.yml      # Ruff, pytest, Docker build & smoke test CI
├── Network_Data/phisingData.csv    # 11,055 labeled URL feature records
├── data_schema/schema.yml          # Expected 31-column schema definition
├── final_model/model_report.json   # Latest benchmark report (pkl files gitignored)
├── network_security/
│   ├── cloud/s3_syncer.py          # Optional AWS S3 artifact sync wrapper
│   ├── components/                 # Ingestion, validation, transformation, trainer
│   ├── constants/                  # Env-configurable pipeline constants
│   ├── entity/                     # Config & artifact dataclasses
│   ├── exception/                  # Safe structured exception wrapper
│   ├── logging/                    # File + stdout logger
│   ├── pipeline/                   # TrainingPipeline & BatchPredictor
│   └── utils/                      # Evaluation, serialization, metrics, NetworkModel
├── templates/                      # Clean HTML dashboard & safely escaped results table
├── tests/                          # Unit & FastAPI integration tests
├── app.py                          # FastAPI service with lifespan model loading
├── main.py                         # Training CLI entrypoint
├── push_data.py                    # Optional MongoDB seeding script
├── Dockerfile                      # Self-contained python:3.11-slim image (non-root)
└── pyproject.toml                  # Ruff & pytest configuration
```

---

## Key Engineering Decisions & Fixes

- **Classification-appropriate evaluation**: Replaced regression `r2_score` model selection with stratified 3-fold CV F1 scoring, plus full precision/recall/accuracy/ROC-AUC/PR-AUC reporting.
- **Artifact optimization**: Replaced `KNNImputer` (2.39 MB pickle, slow lookup at inference, fractional values on discrete `{-1, 0, 1}` features) with `SimpleImputer(strategy="most_frequent")` (1.3 KB pickle — **99.94% smaller**).
- **Schema & drift rigor**: Fixed `DataValidation` to parse all 31 schema columns, validate column names (not just count), return KS-test drift status properly, and fail fast on schema violations.
- **Production-safe API**: Switched to FastAPI `lifespan` model loading, in-memory batch CSV scoring (eliminating shared-file race conditions), Pydantic validation, XSS-safe Jinja2 rendering, non-blocking background `POST /train`, and `/health` readiness check.
- **Security & hygiene**: Removed all hardcoded credentials, eliminated secret stdout prints, untracked `__pycache__`/logs/binaries from git, added `.env.example` and `.dockerignore`, and pinned dependency ranges.
