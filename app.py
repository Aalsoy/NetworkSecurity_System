import io
import json
import os
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, ConfigDict, Field

from network_security.constants.training_pipeline import (
    FINAL_MODEL_DIR,
    MODEL_FILE_NAME,
    MODEL_REPORT_FILE_NAME,
    PREPROCESSOR_FILE_NAME,
    SCHEMA_FILE_PATH,
    TARGET_COLUMN,
)
from network_security.logging.logger import logging
from network_security.pipeline.training_pipeline import TrainingPipeline
from network_security.utils.main_utils.utils import load_object, read_yaml_file
from network_security.utils.ml_utils.model.estimator import NetworkModel

load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(FINAL_MODEL_DIR, MODEL_FILE_NAME))
PREPROCESSOR_PATH = os.getenv(
    "PREPROCESSOR_PATH", os.path.join(FINAL_MODEL_DIR, PREPROCESSOR_FILE_NAME)
)
MODEL_REPORT_PATH = os.getenv(
    "MODEL_REPORT_PATH", os.path.join(FINAL_MODEL_DIR, MODEL_REPORT_FILE_NAME)
)
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000").split(",")
    if origin.strip()
]


def _load_feature_columns() -> list[str]:
    schema = read_yaml_file(SCHEMA_FILE_PATH)
    cols: list[str] = []
    for entry in schema.get("columns", []):
        if isinstance(entry, dict):
            cols.extend(k.strip() for k in entry.keys())
        elif isinstance(entry, str):
            cols.append(entry.strip())
    return [col for col in cols if col != TARGET_COLUMN]


def _load_artifacts(app_state) -> None:
    app_state.feature_columns = _load_feature_columns()
    app_state.network_model = None
    app_state.model_report = None

    if os.path.exists(MODEL_REPORT_PATH):
        with open(MODEL_REPORT_PATH, "r", encoding="utf-8") as file:
            app_state.model_report = json.load(file)

    if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH):
        preprocessor = load_object(PREPROCESSOR_PATH)
        model = load_object(MODEL_PATH)
        app_state.network_model = NetworkModel(preprocessor=preprocessor, model=model)
        logging.info("Loaded model artifacts from %s and %s", MODEL_PATH, PREPROCESSOR_PATH)
    else:
        logging.warning(
            "Model artifacts not found at %s / %s. Run training before calling /predict.",
            MODEL_PATH,
            PREPROCESSOR_PATH,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artifacts(app.state)
    yield


app = FastAPI(
    title="Phishing URL Detection API",
    description="End-to-end MLOps service for classifying phishing vs legitimate URLs.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

templates = Jinja2Templates(directory="templates")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": {
                    "having_IP_Address": -1,
                    "URL_Length": 1,
                    "Shortining_Service": 1,
                    "having_At_Symbol": 1,
                    "double_slash_redirecting": -1,
                    "Prefix_Suffix": -1,
                    "having_Sub_Domain": -1,
                    "SSLfinal_State": -1,
                    "Domain_registeration_length": -1,
                    "Favicon": 1,
                    "port": 1,
                    "HTTPS_token": -1,
                    "Request_URL": 1,
                    "URL_of_Anchor": -1,
                    "Links_in_tags": 1,
                    "SFH": -1,
                    "Submitting_to_email": -1,
                    "Abnormal_URL": -1,
                    "Redirect": 0,
                    "on_mouseover": 1,
                    "RightClick": 1,
                    "popUpWidnow": 1,
                    "Iframe": 1,
                    "age_of_domain": -1,
                    "DNSRecord": -1,
                    "web_traffic": -1,
                    "Page_Rank": -1,
                    "Google_Index": 1,
                    "Links_pointing_to_page": 1,
                    "Statistical_report": -1,
                }
            }
        }
    )

    features: dict[str, int | float] = Field(
        ..., description="Mapping of all 30 phishing URL feature names to indicator values (-1, 0, 1)."
    )


class PredictionResponse(BaseModel):
    prediction: int
    label: Literal["Legitimate", "Phishing"]
    legitimate_probability: float | None = None
    phishing_probability: float | None = None


def _require_model(request: Request) -> NetworkModel:
    network_model: NetworkModel | None = request.app.state.network_model
    if network_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts are not loaded. Run `python main.py` or POST /train first.",
        )
    return network_model


def _validate_features_df(df: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    feature_df = df.drop(columns=[TARGET_COLUMN], errors="ignore")
    missing = [col for col in expected_columns if col not in feature_df.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required feature columns ({len(missing)}): {missing}",
        )
    return feature_df[expected_columns]


def _score_dataframe(network_model: NetworkModel, feature_df: pd.DataFrame) -> pd.DataFrame:
    preds = network_model.predict(feature_df).astype(int)
    result = feature_df.copy()
    result["predicted_label"] = preds
    result["prediction_name"] = result["predicted_label"].map({1: "Legitimate", 0: "Phishing"})
    if hasattr(network_model.model, "predict_proba"):
        probs = network_model.predict_proba(feature_df)[:, 1]
        result["legitimate_probability"] = probs.round(4)
        result["phishing_probability"] = (1.0 - probs).round(4)
    return result


def _run_training_and_reload(app_state) -> None:
    try:
        pipeline = TrainingPipeline()
        pipeline.run_pipeline()
        _load_artifacts(app_state)
        logging.info("Background training finished and artifacts reloaded.")
    except Exception as exc:
        logging.exception("Background training failed: %s", exc)


@app.get("/", response_class=HTMLResponse, tags=["ui"])
async def index(request: Request):
    report = request.app.state.model_report
    best_metrics = None
    best_model_name = None
    if report:
        best_model_name = report.get("best_model")
        best_metrics = report.get("models", {}).get(best_model_name, {}).get("test_metrics")

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "model_loaded": request.app.state.network_model is not None,
            "best_model_name": best_model_name,
            "best_metrics": best_metrics,
        },
    )


@app.get("/health", tags=["monitoring"])
async def health(request: Request):
    report = request.app.state.model_report
    return {
        "status": "ok",
        "model_loaded": request.app.state.network_model is not None,
        "model_name": report.get("best_model") if report else None,
    }


@app.get("/model-info", tags=["monitoring"])
async def model_info(request: Request):
    if request.app.state.model_report is None:
        raise HTTPException(
            status_code=404,
            detail="Model report not found. Run `python main.py` to generate evaluation metrics.",
        )
    return request.app.state.model_report


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(request: Request, payload: PredictionRequest):
    network_model = _require_model(request)
    df = pd.DataFrame([payload.features])
    feature_df = _validate_features_df(df, request.app.state.feature_columns)
    scored = _score_dataframe(network_model, feature_df).iloc[0]

    return PredictionResponse(
        prediction=int(scored["predicted_label"]),
        label=str(scored["prediction_name"]),
        legitimate_probability=(
            float(scored["legitimate_probability"])
            if "legitimate_probability" in scored
            else None
        ),
        phishing_probability=(
            float(scored["phishing_probability"]) if "phishing_probability" in scored else None
        ),
    )


@app.post("/predict/batch", tags=["inference"])
async def predict_batch(
    request: Request,
    file: UploadFile = File(...),
    response_format: Literal["html", "json", "csv"] = Query("html", alias="format"),
):
    network_model = _require_model(request)
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    try:
        raw_bytes = await file.read()
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    feature_df = _validate_features_df(df, request.app.state.feature_columns)
    scored_df = _score_dataframe(network_model, feature_df)

    if response_format == "csv":
        buffer = io.StringIO()
        scored_df.to_csv(buffer, index=False)
        buffer.seek(0)
        return StreamingResponse(
            iter([buffer.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"},
        )

    if response_format == "json":
        return JSONResponse(content={"count": len(scored_df), "predictions": scored_df.to_dict(orient="records")})

    summary = {
        "total": len(scored_df),
        "phishing": int((scored_df["predicted_label"] == 0).sum()),
        "legitimate": int((scored_df["predicted_label"] == 1).sum()),
    }
    display_cols = [
        col
        for col in [
            "prediction_name",
            "phishing_probability",
            "legitimate_probability",
            "SSLfinal_State",
            "URL_of_Anchor",
            "Prefix_Suffix",
            "having_Sub_Domain",
            "web_traffic",
        ]
        if col in scored_df.columns
    ]
    rows = scored_df[display_cols].to_dict(orient="records")
    return templates.TemplateResponse(
        request=request,
        name="table.html",
        context={"columns": display_cols, "rows": rows, "summary": summary},
    )


@app.post("/train", status_code=202, tags=["training"])
async def train_route(request: Request, background_tasks: BackgroundTasks):
    background_tasks.add_task(_run_training_and_reload, request.app.state)
    return {"status": "accepted", "message": "Training pipeline started in the background."}


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
