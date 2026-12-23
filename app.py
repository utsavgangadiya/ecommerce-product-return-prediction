from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "best_return_detection_model.joblib"
EVALUATION_PATH = ROOT_DIR / "models" / "model_evaluation.json"
INSIGHTS_PATH = ROOT_DIR / "models" / "dashboard_insights.json"
EDA_SUMMARY_PATH = ROOT_DIR / "models" / "dashboard_eda.json"
EDA_DATASET_PATH = ROOT_DIR / "datasets" / "ecommerce_return_prediction_feature_engineered.csv"
TRAIN_DATA_PATH = ROOT_DIR / "datasets" / "ecommerce_return_prediction_feature_engineered.csv"
MODEL_DIR = ROOT_DIR / "models"
VALIDATION_PATH = MODEL_DIR / "model_validation_comparison.csv"

DATASET_PATH = EDA_DATASET_PATH
OUTPUT_PATH = EDA_SUMMARY_PATH
DATA_PATH = TRAIN_DATA_PATH

TRAIN_FEATURE_COLUMNS = [
    "customer_age",
    "country",
    "device_type",
    "product_category",
    "product_price_usd",
    "discount_percent",
    "coupon_used",
    "product_rating",
    "past_purchase_count",
    "past_return_rate_pct",
    "session_length_minutes",
    "num_product_views",
    "shipping_method",
    "delivery_time_days",
    "delivery_delay_days",
    "payment_method",
    "total_orders_lifetime",
    "total_returns_lifetime",
    "purchase_frequency_group",
    "price_category",
    "order_month",
    "order_day_of_week",
    "is_weekend",
    "customer_return_history",
]

FEATURE_COLUMNS = TRAIN_FEATURE_COLUMNS

SEGMENT_COLUMNS = (
    "product_category",
    "shipping_method",
    "coupon_used",
)
NUMERIC_COLUMNS = (
    "customer_age",
    "product_price_usd",
    "discount_percent",
    "product_rating",
    "past_purchase_count",
    "delivery_delay_days",
)

RAW_FEATURES = [
    "customer_age",
    "country",
    "device_type",
    "product_category",
    "product_price_usd",
    "discount_percent",
    "coupon_used",
    "product_rating",
    "past_purchase_count",
    "past_return_rate_pct",
    "session_length_minutes",
    "num_product_views",
    "shipping_method",
    "delivery_time_days",
    "delivery_delay_days",
    "payment_method",
    "total_orders_lifetime",
    "total_returns_lifetime",
]

NUMERIC_FEATURES = [
    "customer_age",
    "product_price_usd",
    "discount_percent",
    "product_rating",
    "past_purchase_count",
    "past_return_rate_pct",
    "session_length_minutes",
    "num_product_views",
    "delivery_time_days",
    "delivery_delay_days",
    "total_orders_lifetime",
    "total_returns_lifetime",
    "order_month",
    "order_day_of_week",
    "is_weekend",
]

CATEGORY_OPTIONS = {
    "country": ["AU", "CA", "DE", "FR", "GB", "IN", "US"],
    "device_type": ["Desktop", "Mobile", "Tablet"],
    "product_category": [
        "Beauty",
        "Books",
        "Clothing",
        "Electronics",
        "Home & Kitchen",
        "Shoes",
        "Sports",
        "Toys",
    ],
    "coupon_used": ["No", "Yes"],
    "shipping_method": ["Express", "Same Day", "Standard"],
    "payment_method": [
        "Buy Now Pay Later",
        "Credit Card",
        "Debit Card",
        "Digital Wallet",
        "PayPal",
    ],
}

st.set_page_config(
    page_title="Returns Desk | Order Analytics",
    page_icon="↩",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #252b27;
        --muted: #74766f;
        --accent: #bd583d;
        --accent-dark: #9e422d;
        --paper: #f6f4ef;
        --line: #e6e1d8;
        --panel: #fffefa;
    }

    html, body, [class*="css"] {
        font-family: 'Aptos', 'Segoe UI', sans-serif;
        color: var(--ink);
    }

    .stApp { background: var(--paper); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        background: #272d29;
        border-right: 1px solid #343a35;
    }
    [data-testid="stSidebar"] * { color: #f2efe8; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #c2c2b9;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 0.5rem 0.65rem;
        border-radius: 7px;
        transition: background 140ms ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: #393f3a;
    }

    .brand-mark {
        display: inline-flex;
        width: 36px;
        height: 36px;
        align-items: center;
        justify-content: center;
        border: 1px solid #a65840;
        border-radius: 50%;
        background: #bd583d;
        color: #fff9f0;
        font-family: Georgia, serif;
        font-weight: 700;
        font-size: 19px;
        margin-right: 9px;
        vertical-align: middle;
    }
    .brand-name {
        display: inline-block;
        color: #fffefa;
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 18px;
        font-weight: 700;
        vertical-align: middle;
    }
    .sidebar-caption {
        color: #b7b9b0;
        font-size: 12px;
        line-height: 1.6;
        margin: 12px 0 24px;
    }
    .eyebrow {
        color: var(--accent);
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 9px;
    }
    .page-title {
        color: var(--ink);
        font-family: Georgia, 'Times New Roman', serif;
        font-size: clamp(32px, 3vw, 43px);
        font-weight: 500;
        letter-spacing: -0.035em;
        line-height: 1.15;
        margin: 0 0 8px;
    }
    .page-subtitle {
        color: var(--muted);
        font-size: 14px;
        line-height: 1.65;
        margin: 0 0 16px;
    }
    .section-heading {
        color: var(--ink);
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 21px;
        font-weight: 700;
        margin: 18px 0 8px;
    }
    .hero-card {
        display: grid;
        grid-template-columns: minmax(0, 1.3fr) minmax(230px, 0.7fr);
        gap: 30px;
        align-items: stretch;
        background: #292f2b;
        border: 1px solid #363c37;
        border-radius: 13px;
        color: #fffefa;
        padding: 30px 34px;
        margin: 8px 0 20px;
        box-shadow: 0 12px 30px rgba(37, 43, 39, 0.08);
    }
    .hero-kicker {
        color: #d8957e;
        font-size: 10px;
        font-weight: 750;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin: 0 0 16px;
    }
    .hero-stat {
        color: #fffefa;
        font-family: Georgia, 'Times New Roman', serif;
        font-size: clamp(46px, 6vw, 72px);
        letter-spacing: -0.055em;
        line-height: 1;
        margin: 0;
    }
    .hero-caption {
        color: #d0d1c9;
        font-size: 13px;
        line-height: 1.65;
        margin: 13px 0 0;
        max-width: 540px;
    }
    .hero-aside {
        display: flex;
        flex-direction: column;
        justify-content: center;
        border-left: 1px solid #4a504a;
        padding-left: 28px;
    }
    .hero-aside-label {
        color: #c4c5bc;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .hero-aside strong {
        color: #fffefa;
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 20px;
        font-weight: 500;
        line-height: 1.35;
    }
    .hero-aside span {
        color: #c4c5bc;
        font-size: 12px;
        line-height: 1.6;
        margin-top: 8px;
    }
    .note-card {
        background: var(--panel);
        border: 1px solid var(--line);
        border-left: 3px solid var(--accent);
        border-radius: 8px;
        color: #55574f;
        font-size: 13px;
        line-height: 1.7;
        padding: 15px 18px;
        margin: 14px 0 22px;
    }
    .result-card {
        display: grid;
        grid-template-columns: minmax(0, 1fr) auto;
        align-items: center;
        gap: 20px;
        background: var(--panel);
        border: 1px solid var(--line);
        border-top: 3px solid var(--accent);
        border-radius: 9px;
        padding: 21px 24px;
        margin: 20px 0 12px;
    }
    .result-card.result-low { border-top-color: #63836f; }
    .result-card.result-review { border-top-color: #bd7d3d; }
    .result-card.result-high { border-top-color: #bd583d; }
    .result-label {
        color: var(--muted);
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .result-score {
        color: var(--ink);
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 38px;
        letter-spacing: -0.04em;
        line-height: 1.15;
        margin-top: 5px;
    }
    .result-meter {
        width: min(390px, 42vw);
        height: 7px;
        background: #e9e5dd;
        border-radius: 20px;
        margin-top: 14px;
        overflow: hidden;
    }
    .result-meter span {
        display: block;
        height: 100%;
        background: var(--accent);
        border-radius: inherit;
    }
    .result-low .result-meter span { background: #63836f; }
    .result-review .result-meter span { background: #bd7d3d; }
    .result-risk {
        color: var(--ink);
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 20px;
        text-align: right;
    }
    .result-risk small {
        display: block;
        color: var(--muted);
        font-family: 'Aptos', 'Segoe UI', sans-serif;
        font-size: 11px;
        margin-top: 5px;
    }
    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 9px;
        padding: 14px 13px;
        min-height: 110px;
        box-shadow: 0 3px 12px rgba(37, 43, 39, 0.025);
    }
    div[data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 12px;
    }
    div[data-testid="stMetricValue"] {
        color: var(--ink);
        font-family: Georgia, 'Times New Roman', serif;
        font-size: 24px;
    }
    div[data-testid="stMetricDelta"] {
        color: var(--muted);
        font-size: 11px;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 7px;
        font-weight: 650;
        min-height: 42px;
    }
    .stButton > button[kind="primary"] {
        background: var(--accent);
        border-color: var(--accent);
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--accent-dark);
        border-color: var(--accent-dark);
    }
    div[data-testid="stForm"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 22px;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
    }
    div[data-testid="stFileUploader"] section {
        background: var(--panel);
        border: 1px dashed #c9c1b6;
        border-radius: 9px;
    }
    div[data-testid="stExpander"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #b7b9b0;
    }
    .small-muted {
        color: var(--muted);
        font-size: 12px;
    }

    @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.25rem 1rem 2rem;
        }
        .hero-card {
            grid-template-columns: 1fr;
            gap: 22px;
            padding: 24px;
        }
        .hero-aside {
            border-left: 0;
            border-top: 1px solid #4a504a;
            padding: 18px 0 0;
        }
        .result-card {
            grid-template-columns: 1fr;
        }
        .result-meter {
            width: 100%;
        }
        .result-risk {
            text-align: left;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_detector(
    artifact_modified_ns: int,
    artifact_size_bytes: int,
) -> tuple[Any, float, str]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model was not found: {MODEL_PATH}")
    artifact_stat = MODEL_PATH.stat()
    if (
        artifact_stat.st_mtime_ns != artifact_modified_ns
        or artifact_stat.st_size != artifact_size_bytes
    ):
        raise ValueError("The model artifact changed while the dashboard was loading. Rerun the app.")
    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or "model" not in artifact or "threshold" not in artifact:
        raise ValueError("The saved return-detection artifact is missing its model or threshold.")
    model = artifact["model"]
    threshold = float(artifact["threshold"])
    model_name = str(artifact.get("model_name", type(model).__name__))
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved return-detection model does not support probability predictions.")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The saved decision threshold must be between 0 and 1.")
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("The saved model does not expose its training feature names.")
    artifact_feature_columns = artifact.get("feature_columns")
    model_feature_columns = list(model.feature_names_in_)
    if (
        isinstance(artifact_feature_columns, list)
        and artifact_feature_columns != model_feature_columns
    ):
        raise ValueError(
            "The saved model feature list does not match the model pipeline."
        )
    return model, threshold, model_name


@st.cache_data
def load_evaluation(
    artifact_modified_ns: int,
    artifact_size_bytes: int,
) -> dict[str, Any]:
    if not EVALUATION_PATH.is_file():
        raise FileNotFoundError(f"Model evaluation results were not found: {EVALUATION_PATH}")
    artifact_stat = EVALUATION_PATH.stat()
    if (
        artifact_stat.st_mtime_ns != artifact_modified_ns
        or artifact_stat.st_size != artifact_size_bytes
    ):
        raise ValueError("The evaluation artifact changed while the dashboard was loading. Rerun the app.")
    with EVALUATION_PATH.open(encoding="utf-8") as file:
        evaluation = json.load(file)
    required_keys = {
        "model_name",
        "test_metrics",
    }
    if not isinstance(evaluation, dict) or not required_keys.issubset(evaluation):
        raise ValueError("The saved model evaluation is missing required test results.")
    test_metrics = evaluation["test_metrics"]
    if (
        not isinstance(test_metrics, dict)
        or "accuracy" not in test_metrics
        or not np.isfinite(test_metrics["accuracy"])
        or not 0 <= test_metrics["accuracy"] <= 1
    ):
        raise ValueError("The saved model evaluation has an invalid test accuracy.")
    return evaluation


@st.cache_data
def load_insights() -> dict[str, Any]:
    if not INSIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Dashboard insights were not found: {INSIGHTS_PATH}")
    with INSIGHTS_PATH.open(encoding="utf-8") as file:
        insights = json.load(file)
    required_keys = {
        "total_orders",
        "historical_return_rate",
        "return_rate_by_product_category",
        "return_rate_by_shipping_method",
    }
    if not isinstance(insights, dict) or not required_keys.issubset(insights):
        raise ValueError("Dashboard insights file is missing required aggregate metrics.")
    return insights


@st.cache_data
def load_eda_summary() -> dict[str, Any]:
    if not EDA_SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Aggregate EDA results were not found: {EDA_SUMMARY_PATH}")
    with EDA_SUMMARY_PATH.open(encoding="utf-8") as file:
        summary = json.load(file)
    if not isinstance(summary, dict):
        raise ValueError("Aggregate EDA results must be a JSON object.")
    required_columns = {
        "total_orders",
        "returned_orders",
        "historical_return_rate",
        "median_product_price",
        "outcome_counts",
        "return_rate_by_product_category",
        "monthly_return_rates",
        "return_rate_by_shipping_method",
        "return_rate_by_delivery_status",
        "return_rate_by_coupon",
        "numeric_distributions",
        "numeric_return_correlations",
        "data_quality",
    }
    missing = required_columns.difference(summary)
    if missing:
        raise ValueError(
            "Aggregate EDA results are missing required summaries: "
            + ", ".join(sorted(missing))
        )
    return summary


def prepare_features(data: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    frame = data.copy()
    frame.columns = frame.columns.astype(str).str.strip()
    if frame.empty:
        raise ValueError("The order record contains no data.")
    outcome_columns = {
        "returned",
        "return_rate_pct",
        "return_date",
        "days_to_return",
        "return_reason",
        "refund_amount_usd",
    }
    leaked_columns = sorted(outcome_columns.intersection(frame.columns))
    if leaked_columns:
        raise ValueError(
            "Remove outcome or post-order fields before scoring: "
            + ", ".join(leaked_columns)
        )

    missing = [column for column in RAW_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(
            "The input is missing required order/customer fields: "
            + ", ".join(missing)
        )

    if "order_date" in frame.columns:
        dates = pd.to_datetime(frame["order_date"], errors="coerce")
        if dates.isna().any():
            raise ValueError("The order_date is invalid. Use a date such as 2025-04-18.")
        frame["order_month"] = dates.dt.month
        frame["order_day_of_week"] = dates.dt.dayofweek
        frame["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    elif not {"order_month", "order_day_of_week"}.issubset(frame.columns):
        raise ValueError(
            "Include order_date, or provide both order_month and order_day_of_week."
        )
    elif "is_weekend" not in frame.columns:
        frame["is_weekend"] = (pd.to_numeric(frame["order_day_of_week"]) >= 5).astype(int)
    if "order_date" not in frame.columns:
        frame["is_weekend"] = (pd.to_numeric(frame["order_day_of_week"]) >= 5).astype(int)

    invalid_categories: list[str] = []
    for column, options in CATEGORY_OPTIONS.items():
        frame[column] = frame[column].astype("string").str.strip()
        unknown = frame[column].isna() | ~frame[column].isin(options)
        if unknown.any():
            invalid_categories.append(
                f"{column} (allowed: {', '.join(options)})"
            )
    if invalid_categories:
        raise ValueError(
            "These categorical fields contain missing or unsupported values: "
            + "; ".join(invalid_categories)
        )

    frame["purchase_frequency_group"] = pd.cut(
        pd.to_numeric(frame["past_purchase_count"]),
        bins=[-1, 5, 15, 30, np.inf],
        labels=["Low", "Medium", "High", "Very High"],
    )
    frame["price_category"] = pd.cut(
        pd.to_numeric(frame["product_price_usd"]),
        bins=[0, 25, 100, 300, np.inf],
        labels=["Budget", "Mid Range", "Premium", "Luxury"],
    )
    frame["customer_return_history"] = pd.cut(
        pd.to_numeric(frame["past_return_rate_pct"]),
        bins=[-1, 5, 15, 30, 100],
        labels=["Low", "Moderate", "High", "Very High"],
    )

    invalid_numeric: list[str] = []
    for column in NUMERIC_FEATURES:
        if column in frame.columns:
            converted = pd.to_numeric(frame[column], errors="coerce")
            if converted.isna().any() or not np.isfinite(converted.to_numpy(dtype=float)).all():
                invalid_numeric.append(column)
            frame[column] = converted
    if invalid_numeric:
        raise ValueError(
            "These numeric fields contain blank or non-numeric values: "
            + ", ".join(invalid_numeric)
        )

    bounds = {
        "customer_age": (18, 120),
        "product_price_usd": (0.01, None),
        "discount_percent": (0, 100),
        "product_rating": (0, 5),
        "past_purchase_count": (0, None),
        "past_return_rate_pct": (0, 100),
        "session_length_minutes": (0.01, None),
        "num_product_views": (1, None),
        "delivery_time_days": (1, None),
        "delivery_delay_days": (0, None),
        "total_orders_lifetime": (1, None),
        "total_returns_lifetime": (0, None),
        "order_month": (1, 12),
        "order_day_of_week": (0, 6),
    }
    for column, (minimum, maximum) in bounds.items():
        values = frame[column]
        if (values < minimum).any() or (maximum is not None and (values > maximum).any()):
            upper_bound = f" and at most {maximum}" if maximum is not None else ""
            raise ValueError(f"{column} must be at least {minimum}{upper_bound}.")
    if (frame["total_returns_lifetime"] > frame["total_orders_lifetime"]).any():
        raise ValueError("total_returns_lifetime cannot exceed total_orders_lifetime.")

    unavailable = [column for column in expected_columns if column not in frame.columns]
    if unavailable:
        raise ValueError("Could not prepare model features: " + ", ".join(unavailable))
    return frame.loc[:, expected_columns]


def classify_score(score: float, threshold: float) -> tuple[str, str]:
    if score >= max(0.30, threshold):
        return "High return risk", "high"
    if score >= threshold:
        return "Review recommended", "review"
    return "Lower return risk", "low"


def predict_saved_model(
    model: Any,
    features: pd.DataFrame,
) -> float:
    probabilities = model.predict_proba(features)
    if probabilities.shape[1] < 2:
        raise ValueError("The saved model did not return return/non-return probabilities.")
    score = float(probabilities[0, 1])
    if not np.isfinite(score):
        raise ValueError("The saved model returned an invalid probability.")
    return score


def explain_linear_prediction(
    model: Any,
    features: pd.DataFrame,
) -> pd.DataFrame | None:
    estimator = model.named_steps.get("model")
    preprocessor = model.named_steps.get("preprocessor")
    if estimator is None or preprocessor is None or not hasattr(estimator, "coef_"):
        return None

    transformed = preprocessor.transform(features)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    contributions = np.asarray(transformed)[0] * estimator.coef_[0]
    transformed_names = preprocessor.get_feature_names_out()
    original_features = list(features.columns)
    grouped: dict[str, float] = {}
    for name, contribution in zip(transformed_names, contributions):
        transformed_name = str(name).split("__", maxsplit=1)[-1]
        source = next(
            (
                column
                for column in original_features
                if transformed_name == column
                or transformed_name.startswith(f"{column}_")
            ),
            transformed_name,
        )
        grouped[source] = grouped.get(source, 0.0) + float(contribution)

    explanation = pd.DataFrame(
        [
            {
                "Feature": feature,
                "Contribution to score": contribution,
                "Direction": "Raises score" if contribution > 0 else "Lowers score",
            }
            for feature, contribution in grouped.items()
        ]
    )
    return (
        explanation.assign(_absolute=explanation["Contribution to score"].abs())
        .sort_values("_absolute", ascending=False)
        .drop(columns="_absolute")
        .head(8)
    )


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="eyebrow">{eyebrow}</div>
        <h1 class="page-title">{title}</h1>
        <p class="page-subtitle">{subtitle}</p>
        """,
        unsafe_allow_html=True,
    )



def rate_summary(data: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    grouped = (
        data.groupby(column, dropna=False, observed=True)["returned"]
        .agg(orders="size", returns="sum", return_rate="mean")
        .reset_index()
        .sort_values("return_rate", ascending=False)
    )
    return [
        {
            "name": str(row[column]),
            "orders": int(row["orders"]),
            "returns": int(row["returns"]),
            "return_rate": float(row["return_rate"]),
        }
        for _, row in grouped.iterrows()
    ]


def build_summary(data: pd.DataFrame) -> dict[str, Any]:
    required = {
        "order_date",
        "returned",
        "product_price_usd",
        *SEGMENT_COLUMNS,
        *NUMERIC_COLUMNS,
    }
    missing = required.difference(data.columns)
    if data.empty or missing:
        raise ValueError(
            "EDA source is empty or missing required columns: "
            + ", ".join(sorted(missing))
        )

    data = data.copy()
    data["order_date"] = pd.to_datetime(data["order_date"], errors="coerce")
    data["returned"] = pd.to_numeric(data["returned"], errors="coerce")
    if data["order_date"].isna().any():
        raise ValueError("EDA source contains invalid order dates.")
    if data["returned"].isna().any() or not data["returned"].isin([0, 1]).all():
        raise ValueError("EDA source target must contain only 0 and 1.")
    data["returned"] = data["returned"].astype(int)

    monthly = (
        data.assign(month=data["order_date"].dt.to_period("M").astype(str))
        .groupby("month", sort=True)["returned"]
        .agg(orders="size", returns="sum", return_rate="mean")
        .reset_index()
    )
    delay_data = data.assign(
        delivery_status=np.select(
            [
                data["delivery_delay_days"].eq(0),
                data["delivery_delay_days"].le(2),
            ],
            ["On time", "1-2 days late"],
            default="3+ days late",
        )
    )

    distributions: dict[str, list[dict[str, Any]]] = {}
    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        bins = pd.cut(values, bins=10)
        counts = bins.value_counts(sort=False)
        distributions[column] = [
            {"range": str(interval), "orders": int(count)}
            for interval, count in counts.items()
        ]

    correlations = (
        data[list(NUMERIC_COLUMNS)]
        .corrwith(data["returned"], method="spearman")
        .dropna()
        .sort_values()
    )
    outcome_counts = data["returned"].value_counts().sort_index()
    return {
        "total_orders": int(len(data)),
        "returned_orders": int(data["returned"].sum()),
        "historical_return_rate": float(data["returned"].mean()),
        "median_product_price": float(data["product_price_usd"].median()),
        "data_quality": {
            "missing_values": int(data.isna().sum().sum()),
            "duplicate_rows": int(data.duplicated().sum()),
            "columns": int(data.shape[1]),
        },
        "outcome_counts": [
            {
                "name": "Not returned" if int(label) == 0 else "Returned",
                "orders": int(count),
            }
            for label, count in outcome_counts.items()
        ],
        "return_rate_by_product_category": rate_summary(data, "product_category"),
        "monthly_return_rates": [
            {
                "month": str(row["month"]),
                "orders": int(row["orders"]),
                "returns": int(row["returns"]),
                "return_rate": float(row["return_rate"]),
            }
            for _, row in monthly.iterrows()
        ],
        "return_rate_by_shipping_method": rate_summary(data, "shipping_method"),
        "return_rate_by_delivery_status": rate_summary(
            delay_data,
            "delivery_status",
        ),
        "return_rate_by_coupon": rate_summary(data, "coupon_used"),
        "numeric_distributions": distributions,
        "numeric_return_correlations": [
            {"name": str(name), "correlation": float(value)}
            for name, value in correlations.items()
        ],
    }


def run_dashboard_eda() -> None:
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(f"EDA source dataset was not found: {DATASET_PATH}")
    summary = build_summary(pd.read_csv(DATASET_PATH))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = OUTPUT_PATH.with_suffix(OUTPUT_PATH.suffix + ".tmp")
    temporary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temporary_path, OUTPUT_PATH)
    print(f"Saved aggregate EDA summary: {OUTPUT_PATH} ({summary['total_orders']:,} orders)")

def build_preprocessor(features: pd.DataFrame, *, dense: bool = False) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = [
        column for column in features.columns if column not in numeric_columns
    ]
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=not dense,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        sparse_threshold=0 if dense else 0.3,
    )


def build_candidates(features: pd.DataFrame) -> list[tuple[str, Pipeline]]:
    sparse_preprocessor = build_preprocessor(features)
    candidates: list[tuple[str, Pipeline]] = []

    def add_candidate(
        name: str,
        model: Any,
        preprocessor: ColumnTransformer = sparse_preprocessor,
    ) -> None:
        pipeline = Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("model", model),
            ]
        )
        candidates.append((name, pipeline))

    for regularization in (0.03, 0.1, 1.0):
        add_candidate(
            f"Logistic Regression (C={regularization:g})",
            LogisticRegression(
                C=regularization,
                class_weight="balanced",
                max_iter=2000,
                solver="liblinear",
                random_state=42,
            ),
        )

    add_candidate(
        "Logistic Regression (accuracy-first, C=0.03)",
        LogisticRegression(
            C=0.03,
            max_iter=2000,
            solver="liblinear",
            random_state=42,
        ),
    )

    add_candidate(
        "Logistic Regression L1 feature selection (C=0.03)",
        LogisticRegression(
            C=0.03,
            class_weight="balanced",
            l1_ratio=1.0,
            max_iter=2000,
            solver="liblinear",
            random_state=42,
        ),
    )

    for depth, leaf_size in ((5, 10), (10, 20)):
        add_candidate(
            f"Decision Tree (depth={depth})",
            DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=leaf_size,
                min_samples_split=20,
                class_weight="balanced",
                random_state=42,
            ),
        )

    add_candidate(
        "Random Forest",
        RandomForestClassifier(
            n_estimators=160,
            max_depth=14,
            min_samples_leaf=5,
            max_features=0.8,
            class_weight="balanced_subsample",
            n_jobs=4,
            random_state=42,
        ),
    )

    for depth, positive_weight in ((2, 1.0), (3, 1.0), (3, 2.5), (3, 4.48)):
        add_candidate(
            f"XGBoost (depth={depth}, positive_weight={positive_weight:g})",
            XGBClassifier(
                n_estimators=180,
                max_depth=depth,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=5,
                reg_lambda=5,
                scale_pos_weight=positive_weight,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=4,
                random_state=42,
            ),
        )

    dense_preprocessor = build_preprocessor(features, dense=True)
    for leaf_count in (7, 15):
        add_candidate(
            f"Histogram Gradient Boosting (leaves={leaf_count})",
            HistGradientBoostingClassifier(
                max_iter=160,
                max_leaf_nodes=leaf_count,
                learning_rate=0.05,
                min_samples_leaf=30,
                l2_regularization=1,
                class_weight="balanced",
                random_state=42,
            ),
            dense_preprocessor,
        )

    return candidates


def best_f1_threshold(
    labels: pd.Series,
    probabilities: np.ndarray,
) -> tuple[float, float, float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    best_index = int(np.nanargmax(f1_values))
    return (
        float(thresholds[best_index]),
        float(f1_values[best_index]),
        float(precision[best_index]),
        float(recall[best_index]),
    )


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(json_safe(payload), indent=2),
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def run_model_training() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training dataset was not found: {DATA_PATH}")
    frame = pd.read_csv(DATA_PATH)
    if frame.empty:
        raise ValueError("The training dataset is empty.")
    required = set(FEATURE_COLUMNS) | {"order_date", "returned", "return_rate_pct"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "The training dataset is missing required columns: "
            + ", ".join(sorted(missing))
        )
    if frame["returned"].isna().any() or not frame["returned"].isin([0, 1]).all():
        raise ValueError("The returned target must contain only 0 and 1.")

    frame["order_date"] = pd.to_datetime(frame["order_date"], errors="coerce")
    if frame["order_date"].isna().any():
        raise ValueError("The training dataset contains invalid order dates.")
    frame = frame.drop_duplicates().sort_values("order_date").reset_index(drop=True)

    train_end = frame["order_date"].quantile(0.75)
    validation_end = frame["order_date"].quantile(0.875)
    train_mask = frame["order_date"] < train_end
    validation_mask = (
        (frame["order_date"] >= train_end)
        & (frame["order_date"] < validation_end)
    )
    test_mask = frame["order_date"] >= validation_end
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("Could not create non-empty chronological data partitions.")

    X = frame.loc[:, FEATURE_COLUMNS]
    y = frame["returned"].astype(int)
    X_train = X.loc[train_mask].reset_index(drop=True)
    y_train = y.loc[train_mask].reset_index(drop=True)
    X_validation = X.loc[validation_mask].reset_index(drop=True)
    y_validation = y.loc[validation_mask].reset_index(drop=True)
    X_test = X.loc[test_mask].reset_index(drop=True)
    y_test = y.loc[test_mask].reset_index(drop=True)

    print(
        f"Chronological split: train={len(X_train):,}, "
        f"validation={len(X_validation):,}, test={len(X_test):,}",
        flush=True,
    )
    print(
        f"Dates: train through {train_end.date()}, "
        f"validation before {validation_end.date()}, "
        f"test from {validation_end.date()}",
        flush=True,
    )

    validation_results: list[dict[str, Any]] = []
    candidate_models: dict[str, Any] = {}
    for name, candidate in build_candidates(X_train):
        print(f"Fit {name}", flush=True)
        candidate.fit(X_train, y_train)
        probabilities = candidate.predict_proba(X_validation)[:, 1]
        threshold, f1, precision, recall = best_f1_threshold(
            y_validation,
            probabilities,
        )
        result = {
            "Model": name,
            "Validation threshold": threshold,
            "Validation precision": precision,
            "Validation recall": recall,
            "Validation F1": f1,
            "Validation ROC-AUC": float(
                roc_auc_score(y_validation, probabilities)
            ),
            "Validation PR-AUC": float(
                average_precision_score(y_validation, probabilities)
            ),
            "Validation Brier": float(
                brier_score_loss(y_validation, probabilities)
            ),
        }
        validation_results.append(result)
        candidate_models[name] = candidate
        print(
            f"  F1={f1:.4f}, precision={precision:.4f}, "
            f"recall={recall:.4f}, PR-AUC={result['Validation PR-AUC']:.4f}",
            flush=True,
        )

    logistic_name = "Logistic Regression (C=0.03)"
    calibrated_name = "Sigmoid-calibrated Logistic Regression (C=0.03)"
    calibrated_model = CalibratedClassifierCV(
        estimator=clone(candidate_models[logistic_name]),
        method="sigmoid",
        cv=TimeSeriesSplit(n_splits=3),
    )
    print(f"Fit {calibrated_name}", flush=True)
    calibrated_model.fit(X_train, y_train)
    calibrated_probabilities = calibrated_model.predict_proba(X_validation)[:, 1]
    calibrated_threshold, calibrated_f1, calibrated_precision, calibrated_recall = (
        best_f1_threshold(y_validation, calibrated_probabilities)
    )
    calibrated_result = {
        "Model": calibrated_name,
        "Validation threshold": calibrated_threshold,
        "Validation precision": calibrated_precision,
        "Validation recall": calibrated_recall,
        "Validation F1": calibrated_f1,
        "Validation ROC-AUC": float(
            roc_auc_score(y_validation, calibrated_probabilities)
        ),
        "Validation PR-AUC": float(
            average_precision_score(y_validation, calibrated_probabilities)
        ),
        "Validation Brier": float(
            brier_score_loss(y_validation, calibrated_probabilities)
        ),
    }
    validation_results.append(calibrated_result)
    candidate_models[calibrated_name] = calibrated_model
    print(
        f"  F1={calibrated_f1:.4f}, PR-AUC={calibrated_result['Validation PR-AUC']:.4f}, "
        f"Brier={calibrated_result['Validation Brier']:.4f}",
        flush=True,
    )

    accuracy_first_name = "Logistic Regression (accuracy-first, C=0.03)"
    accuracy_candidates = [accuracy_first_name, logistic_name]
    stratified_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stratified_scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "recall_returned": "recall",
    }
    stratified_cv_results: dict[str, dict[str, float]] = {}
    for name in accuracy_candidates:
        print(f"5-fold StratifiedKFold: {name}", flush=True)
        fold_scores = cross_validate(
            clone(candidate_models[name]),
            X_train,
            y_train,
            cv=stratified_cv,
            scoring=stratified_scoring,
            n_jobs=1,
        )
        stratified_cv_results[name] = {
            "accuracy_mean": float(fold_scores["test_accuracy"].mean()),
            "accuracy_std": float(fold_scores["test_accuracy"].std()),
            "balanced_accuracy_mean": float(
                fold_scores["test_balanced_accuracy"].mean()
            ),
            "returned_recall_mean": float(
                fold_scores["test_recall_returned"].mean()
            ),
        }
        matching_row = next(row for row in validation_results if row["Model"] == name)
        matching_row.update(
            {
                "Stratified CV accuracy": stratified_cv_results[name]["accuracy_mean"],
                "Stratified CV accuracy std": stratified_cv_results[name][
                    "accuracy_std"
                ],
                "Stratified CV balanced accuracy": stratified_cv_results[name][
                    "balanced_accuracy_mean"
                ],
                "Stratified CV returned recall": stratified_cv_results[name][
                    "returned_recall_mean"
                ],
            }
        )
        print(
            f"  accuracy={stratified_cv_results[name]['accuracy_mean']:.4f}, "
            f"balanced_accuracy={stratified_cv_results[name]['balanced_accuracy_mean']:.4f}, "
            f"returned_recall={stratified_cv_results[name]['returned_recall_mean']:.4f}",
            flush=True,
        )

    baseline_cv_scores = cross_validate(
        DummyClassifier(strategy="most_frequent"),
        X_train,
        y_train,
        cv=stratified_cv,
        scoring=stratified_scoring,
        n_jobs=1,
    )
    baseline_cv = {
        "accuracy_mean": float(baseline_cv_scores["test_accuracy"].mean()),
        "accuracy_std": float(baseline_cv_scores["test_accuracy"].std()),
        "balanced_accuracy_mean": float(
            baseline_cv_scores["test_balanced_accuracy"].mean()
        ),
        "returned_recall_mean": float(
            baseline_cv_scores["test_recall_returned"].mean()
        ),
    }

    selected_name = max(
        accuracy_candidates,
        key=lambda name: stratified_cv_results[name]["accuracy_mean"],
    )
    selected_validation = next(
        row for row in validation_results if row["Model"] == selected_name
    )
    selected_model = candidate_models[selected_name]
    threshold = 0.5
    validation_probabilities = selected_model.predict_proba(X_validation)[:, 1]
    validation_predictions = (validation_probabilities >= threshold).astype(int)
    selected_validation.update(
        {
            "Validation threshold": threshold,
            "Validation accuracy": float(
                accuracy_score(y_validation, validation_predictions)
            ),
            "Validation precision": float(
                precision_score(y_validation, validation_predictions, zero_division=0)
            ),
            "Validation recall": float(
                recall_score(y_validation, validation_predictions, zero_division=0)
            ),
            "Validation F1": float(
                f1_score(y_validation, validation_predictions, zero_division=0)
            ),
        }
    )
    test_probabilities = selected_model.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1],
    ).ravel()
    report = classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Not returned", "Returned"],
        output_dict=True,
        zero_division=0,
    )
    evaluation = {
        "model_name": selected_name,
        "threshold": threshold,
        "threshold_selection": "Default probability threshold of 0.5; not tuned against the holdout",
        "model_selection": "Highest mean accuracy among unweighted and class-weighted Logistic Regression using 5-fold StratifiedKFold on the training partition",
        "cv_metrics": stratified_cv_results[selected_name],
        "majority_baseline_cv_metrics": baseline_cv,
        "validation_metrics": {
            key: selected_validation[key]
            for key in selected_validation
            if key.startswith("Validation ")
        },
        "test_period_start": str(frame.loc[test_mask, "order_date"].min().date()),
        "test_period_end": str(frame.loc[test_mask, "order_date"].max().date()),
        "test_rows": int(len(y_test)),
        "test_return_rate": float(y_test.mean()),
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, test_predictions)),
            "precision": float(
                precision_score(y_test, test_predictions, zero_division=0)
            ),
            "recall": float(recall_score(y_test, test_predictions, zero_division=0)),
            "f1": float(f1_score(y_test, test_predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, test_probabilities)),
            "pr_auc": float(average_precision_score(y_test, test_probabilities)),
            "brier_score": float(brier_score_loss(y_test, test_probabilities)),
        },
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "classification_report": report,
        "calibration_experiment": {
            "method": "Sigmoid calibration with expanding-window cross-validation",
            "uncalibrated_validation_brier": next(
                row["Validation Brier"]
                for row in validation_results
                if row["Model"] == logistic_name
            ),
            "calibrated_validation_brier": calibrated_result["Validation Brier"],
            "uncalibrated_validation_f1": next(
                row["Validation F1"]
                for row in validation_results
                if row["Model"] == logistic_name
            ),
            "calibrated_validation_f1": calibrated_result["Validation F1"],
            "decision": "Keep the uncalibrated score to prioritize F1; label it as a model score, not a calibrated probability.",
        },
        "test_note": "The latest chronological partition is reserved for final evaluation and is not used for fitting, candidate selection, cross-validation, or threshold tuning.",
    }
    artifact = {
        "model": selected_model,
        "model_name": selected_name,
        "threshold": threshold,
        "threshold_selection": evaluation["threshold_selection"],
        "feature_columns": FEATURE_COLUMNS,
        "training_period_end": str(
            frame.loc[train_mask, "order_date"].max().date()
        ),
    }

    MODEL_DIR.mkdir(exist_ok=True)
    temporary_model_path = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".tmp")
    joblib.dump(artifact, temporary_model_path)
    os.replace(temporary_model_path, MODEL_PATH)
    validation_results.sort(
        key=lambda row: row.get("Stratified CV accuracy", -1.0),
        reverse=True,
    )
    pd.DataFrame(validation_results).to_csv(VALIDATION_PATH, index=False)
    write_json(EVALUATION_PATH, evaluation)

    print(f"\nSelected model: {selected_name}")
    print(f"Decision threshold: {threshold:.4f}")
    print("Final chronological test metrics:")
    print(json.dumps(evaluation["test_metrics"], indent=2))

# Command-line entry points for rebuilding dashboard data and retraining the model.
if "--build-dashboard-eda" in sys.argv:
    run_dashboard_eda()
    raise SystemExit(0)
if "--train-model" in sys.argv:
    run_model_training()
    raise SystemExit(0)

try:
    model_stat = MODEL_PATH.stat()
    evaluation_stat = EVALUATION_PATH.stat()
    detector, saved_threshold, model_name = load_detector(
        model_stat.st_mtime_ns,
        model_stat.st_size,
    )
    evaluation = load_evaluation(
        evaluation_stat.st_mtime_ns,
        evaluation_stat.st_size,
    )
    insights = load_insights()
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(f"Dashboard setup error: {exc}")
    st.info("Keep app.py beside the datasets and models folders, then verify the trained model files.")
    st.stop()

expected_features = list(detector.feature_names_in_)
if evaluation["model_name"] != model_name:
    st.error("The deployed model and saved evaluation result refer to different models.")
    st.warning(
        "This usually means the model and evaluation files were regenerated separately "
        "or an old copy of one file was deployed."
    )
    st.code(
        "python app.py --train-model",
        language="powershell",
    )
    if DATA_PATH.is_file():
        if st.button("Repair model and evaluation files", type="primary"):
            try:
                run_model_training()
                st.cache_resource.clear()
                st.cache_data.clear()
                st.success("Model artifacts regenerated. Reloading the dashboard...")
                st.rerun()
            except (FileNotFoundError, ValueError, OSError) as exc:
                st.error(f"Could not repair the model artifacts: {exc}")
    else:
        st.info(
            "Restore ecommerce_return_prediction_feature_engineered.csv in the datasets "
            "folder before regenerating the artifacts."
        )
    st.stop()

with st.sidebar:
    st.markdown(
        '<span class="brand-mark">R</span><span class="brand-name">Returns Desk</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-caption">A practical workspace for order reviews and return patterns.</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "YOUR WORKSPACE",
        [
            "Overview",
            "Predict an order",
            "Exploratory analysis",
            "Model evaluation",
        ],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("CURRENT DETECTOR")
    st.markdown(f"**{model_name} · return review**")

threshold = float(saved_threshold)

if page == "Overview":
    total_orders = int(insights["total_orders"])
    historical_return_rate = float(insights["historical_return_rate"])
    returned_orders = int(insights["returned_orders"])
    render_page_header(
        "RETURNS DESK  /  PORTFOLIO",
        "A clearer view of what comes back.",
        "A practical snapshot of historical order volume and customer return patterns.",
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <div>
                <p class="hero-kicker">Across the order sample</p>
                <p class="hero-stat">{historical_return_rate:.1%}</p>
                <p class="hero-caption">
                    of {total_orders:,} orders were returned. That's about one in
                    {max(1, round(1 / historical_return_rate))} orders in this dataset.
                    Use it as context for today's reviews, not as a forecast.
                </p>
            </div>
            <div class="hero-aside">
                <span class="hero-aside-label">For the team</span>
                <strong>Start with the order. Let the data add context.</strong>
                <span>Score an individual order, then review its details before acting.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpi_cols = st.columns(4, gap="medium")
    kpi_cols[0].metric("Orders", f"{total_orders:,}")
    kpi_cols[1].metric("Returned", f"{returned_orders:,}")
    kpi_cols[2].metric(
        "Product categories",
        f"{len(insights['return_rate_by_product_category']):,}",
    )
    kpi_cols[3].metric(
        "Shipping methods",
        f"{len(insights['return_rate_by_shipping_method']):,}",
    )

    st.markdown(
        """
        <div class="note-card">
            Historical return rates describe this dataset, not a forecast.
            The model's held-out evaluation is available on the separate Model evaluation page.
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="section-heading">Returns by product category</div>', unsafe_allow_html=True)
        category_rates = pd.Series(
            {
                item["name"]: float(item["return_rate"]) * 100
                for item in insights["return_rate_by_product_category"]
            },
            name="Return rate (%)",
        ).sort_values(ascending=False)
        st.bar_chart(category_rates, horizontal=True, color="#bd583d")
    with right:
        st.markdown('<div class="section-heading">Returns by shipping method</div>', unsafe_allow_html=True)
        shipping_rates = pd.Series(
            {
                item["name"]: float(item["return_rate"]) * 100
                for item in insights["return_rate_by_shipping_method"]
            },
            name="Return rate (%)",
        ).sort_values(ascending=False)
        st.bar_chart(shipping_rates, horizontal=True, color="#bd7d3d")

elif page == "Predict an order":
    render_page_header(
        "ORDER SCORING",
        "Predict return risk",
        f"Enter the order details below. {model_name} will return an estimated score and a review recommendation.",
    )

    with st.expander("Decision threshold", expanded=False):
        threshold = st.slider(
            "Flag an order for review when its score is at least",
            min_value=0.0,
            max_value=1.0,
            value=float(saved_threshold),
            step=0.005,
            format="%.2f",
            help="The default was selected on the validation period. Raising it reduces reviews but may miss more returns.",
        )

    with st.form("single_order_form"):
        st.markdown("#### Order and customer")
        col1, col2, col3 = st.columns(3)
        with col1:
            today = date.today()
            order_date = st.date_input(
                "Order date",
                value=today,
                max_value=today,
                help="Future order dates are not allowed.",
            )
            customer_age = st.number_input("Customer age", min_value=18, max_value=100, value=35)
            country = st.selectbox("Country", CATEGORY_OPTIONS["country"], index=6)
            device_type = st.selectbox("Device", CATEGORY_OPTIONS["device_type"], index=1)
        with col2:
            past_purchase_count = st.number_input("Past purchases", min_value=0, max_value=10000, value=8)
            past_return_rate_pct = st.number_input("Past return rate (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
            total_orders_lifetime = st.number_input("Lifetime orders", min_value=1, max_value=10000, value=9)
            total_returns_lifetime = st.number_input("Lifetime returns", min_value=0, max_value=10000, value=1)
        with col3:
            session_length_minutes = st.number_input("Session length (minutes)", min_value=0.1, max_value=1000.0, value=12.0, step=0.5)
            num_product_views = st.number_input("Product views", min_value=1, max_value=1000, value=8)
            shipping_method = st.selectbox("Shipping method", CATEGORY_OPTIONS["shipping_method"])
            payment_method = st.selectbox("Payment method", CATEGORY_OPTIONS["payment_method"])

        st.markdown("#### Product")
        col1, col2, col3 = st.columns(3)
        with col1:
            product_category = st.selectbox("Product category", CATEGORY_OPTIONS["product_category"])
            product_price_usd = st.number_input("Product price (USD)", min_value=0.01, max_value=100000.0, value=65.0, step=1.0)
        with col2:
            discount_percent = st.number_input("Discount (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5)
            coupon_used = st.selectbox("Coupon used", CATEGORY_OPTIONS["coupon_used"])
        with col3:
            product_rating = st.number_input("Product rating", min_value=0.0, max_value=5.0, value=4.0, step=0.1)
            delivery_time_days = st.number_input("Delivery time (days)", min_value=1, max_value=365, value=4)
            delivery_delay_days = st.number_input("Delivery delay (days)", min_value=0, max_value=365, value=0)

        submitted = st.form_submit_button("Calculate return risk", type="primary", width="stretch")

    if submitted:
        today = date.today()
        if order_date > today:
            st.error(f"Order date cannot be in the future. Choose {today.strftime('%d-%m-%Y')} or earlier.")
            st.stop()

        order = pd.DataFrame(
            [
                {
                    "order_date": pd.Timestamp(order_date),
                    "customer_age": customer_age,
                    "country": country,
                    "device_type": device_type,
                    "product_category": product_category,
                    "product_price_usd": product_price_usd,
                    "discount_percent": discount_percent,
                    "coupon_used": coupon_used,
                    "product_rating": product_rating,
                    "past_purchase_count": past_purchase_count,
                    "past_return_rate_pct": past_return_rate_pct,
                    "session_length_minutes": session_length_minutes,
                    "num_product_views": num_product_views,
                    "shipping_method": shipping_method,
                    "delivery_time_days": delivery_time_days,
                    "delivery_delay_days": delivery_delay_days,
                    "payment_method": payment_method,
                    "total_orders_lifetime": total_orders_lifetime,
                    "total_returns_lifetime": total_returns_lifetime,
                }
            ]
        )
        try:
            features = prepare_features(order, expected_features)
            score = predict_saved_model(detector, features)
        except (ValueError, KeyError) as exc:
            st.error(f"Could not score this order: {exc}")
            st.stop()
        label, risk_level = classify_score(score, threshold)
        st.markdown("---")
        st.markdown(
            f"""
            <div class="result-card result-{risk_level}" role="status">
                <div>
                    <div class="result-label">Estimated return score</div>
                    <div class="result-score">{score:.1%}</div>
                    <div class="result-meter" aria-label="Score {score:.1%}">
                        <span style="width: {min(max(score, 0.0), 1.0):.1%}"></span>
                    </div>
                </div>
                <div class="result-risk">
                    {label}
                    <small>Review threshold: {threshold:.1%}</small>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if risk_level == "high":
            st.warning("Prioritize this order for a return-prevention or fulfillment review.")
        elif risk_level == "review":
            st.info("This order meets the model's review threshold. Check the order details before taking action.")
        else:
            st.success("This order is below the current review threshold.")
        st.caption(
            "This is a model score, not a guarantee. Use it to support—not replace—business decisions."
        )
        explanation = explain_linear_prediction(detector, features)
        if explanation is not None:
            with st.expander("Why did the model assign this score?", expanded=False):
                st.dataframe(
                    explanation.style.format(
                        {"Contribution to score": "{:+.3f}"}
                    ),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Contributions are in model log-odds space and describe this prediction; "
                    "they are not causal effects."
                )

elif page == "Exploratory analysis":
    try:
        eda_summary = load_eda_summary()
    except (FileNotFoundError, ValueError, OSError) as exc:
        st.error(f"Could not load aggregate EDA results: {exc}")
        st.stop()

    return_rate = float(eda_summary["historical_return_rate"])
    render_page_header(
        "EXPLORATORY DATA ANALYSIS",
        "Patterns behind product returns",
        "Explore aggregated order outcomes, customer and product segments, delivery patterns, and numeric associations.",
    )

    kpi_cols = st.columns(2, gap="medium")
    kpi_cols[0].metric("Orders analyzed", f"{int(eda_summary['total_orders']):,}")
    kpi_cols[1].metric("Returned orders", f"{int(eda_summary['returned_orders']):,}")
    kpi_cols = st.columns(2, gap="medium")
    kpi_cols[0].metric("Overall return rate", f"{return_rate:.1%}")
    kpi_cols[1].metric(
        "Median product price",
        f"${float(eda_summary['median_product_price']):,.2f}",
    )

    outcome_counts = (
        pd.DataFrame(eda_summary["outcome_counts"])
        .set_index("name")[["orders"]]
        .rename_axis("Outcome")
        .rename(columns={"orders": "Orders"})
    )
    category_rates = pd.DataFrame(
        eda_summary["return_rate_by_product_category"]
    ).rename(columns={"name": "product_category"})
    monthly_rates = pd.DataFrame(eda_summary["monthly_return_rates"]).rename(
        columns={"month": "Month"}
    )
    shipping_rates = pd.DataFrame(
        eda_summary["return_rate_by_shipping_method"]
    ).rename(columns={"name": "shipping_method"})
    delay_rates = pd.DataFrame(
        eda_summary["return_rate_by_delivery_status"]
    ).rename(columns={"name": "delivery_status"})
    coupon_rates = pd.DataFrame(eda_summary["return_rate_by_coupon"]).rename(
        columns={"name": "coupon_used"}
    )

    st.markdown('<div class="section-heading">Order outcomes and category patterns</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="small")
    with left:
        st.markdown("**Returned vs. kept orders**")
        st.bar_chart(outcome_counts, horizontal=True, color="#bd583d", height=180)
        st.caption("The target is imbalanced, so accuracy alone can hide missed returns.")
    with right:
        st.markdown("**Return rate by product category**")
        st.bar_chart(
            category_rates.set_index("product_category")[["return_rate"]].rename(
                columns={"return_rate": "Return rate"}
            ),
            horizontal=True,
            color="#bd7d3d",
            height=210,
        )

    st.markdown('<div class="section-heading">Timing, delivery, and promotion</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="small")
    with left:
        st.markdown("**Monthly return rate**")
        st.line_chart(
            monthly_rates.set_index("Month")[["return_rate"]].rename_axis("Month"),
            color="#bd583d",
            height=210,
        )
        st.caption("Monthly rates are descriptive; they do not establish a seasonal cause.")
    with right:
        st.markdown("**Return rate by shipping method**")
        st.bar_chart(
            shipping_rates.set_index("shipping_method")[["return_rate"]].rename(
                columns={"return_rate": "Return rate"}
            ),
            horizontal=True,
            color="#bd7d3d",
            height=210,
        )

    st.markdown('<div class="section-heading">Delivery and numeric distributions</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="small")
    with left:
        st.markdown("**Return rate by delivery delay**")
        st.bar_chart(
            delay_rates.set_index("delivery_status")[["return_rate"]].rename(
                columns={"return_rate": "Return rate"}
            ),
            horizontal=True,
            color="#bd7d3d",
            height=210,
        )
    with right:
        distribution_options = list(eda_summary["numeric_distributions"])
        distribution_column = st.selectbox("Numeric feature", distribution_options)
        distribution_counts = pd.DataFrame(
            eda_summary["numeric_distributions"][distribution_column]
        ).set_index("range")[["orders"]].rename(
            columns={"orders": "Orders"}
        )
        st.markdown(f"**Distribution of {distribution_column.replace('_', ' ')}**")
        st.bar_chart(distribution_counts, color="#bd583d", height=210)

    st.markdown('<div class="section-heading">Customer and order signals</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="small")
    with left:
        st.markdown("**Return rate by coupon use**")
        st.bar_chart(
            coupon_rates.set_index("coupon_used")[["return_rate"]].rename(
                columns={"return_rate": "Return rate"}
            ),
            color="#bd583d",
            height=190,
        )
    with right:
        numeric_correlations = pd.DataFrame(
            eda_summary["numeric_return_correlations"]
        ).set_index("name")[["correlation"]].rename(
            columns={"correlation": "Spearman correlation with return"}
        )
        numeric_correlations = numeric_correlations.sort_values(
            "Spearman correlation with return"
        )
        st.markdown("**Numeric associations with returns**")
        st.bar_chart(
            numeric_correlations,
            horizontal=True,
            color="#bd7d3d",
            height=210,
        )
        st.caption("Associations are not causal effects; values near zero have little monotonic relationship.")

    top_category = category_rates.loc[category_rates["return_rate"].idxmax()]
    low_category = category_rates.loc[category_rates["return_rate"].idxmin()]
    top_coupon = coupon_rates.loc[coupon_rates["return_rate"].idxmax()]
    insight_text = (
        f"**Category spread:** {top_category['product_category']} has the highest observed "
        f"return rate ({top_category['return_rate']:.1%}); "
        f"{low_category['product_category']} has the lowest ({low_category['return_rate']:.1%}). "
        f"The gap is {(top_category['return_rate'] - low_category['return_rate']):.1%}.\n\n"
        f"**Coupon segment:** {top_coupon['coupon_used']} orders have a "
        f"{top_coupon['return_rate']:.1%} observed return rate."
    )
    st.info(insight_text + "\n\nSegment rates are descriptive; compare sample sizes and do not infer causation.")

    with st.expander("Segment counts and return rates", expanded=False):
        display_rates = category_rates.rename(
            columns={"product_category": "Product category", "orders": "Orders", "return_rate": "Return rate"}
        )
        display_rates["Return rate"] = display_rates["Return rate"].map(lambda value: f"{value:.1%}")
        st.dataframe(display_rates, hide_index=True, width="stretch")
        st.markdown("**Data quality**")
        quality = eda_summary["data_quality"]
        quality_columns = st.columns(3)
        quality_columns[0].metric("Missing values", f"{quality['missing_values']:,}")
        quality_columns[1].metric("Duplicate rows", f"{quality['duplicate_rows']:,}")
        quality_columns[2].metric("Source columns", f"{quality['columns']:,}")

elif page == "Model evaluation":
    render_page_header(
        "HELD-OUT MODEL EVALUATION",
        "Accuracy, shown plainly",
        "This is the deployed model’s accuracy on a chronological holdout that was not used for training or model selection.",
    )
    test_metrics = evaluation["test_metrics"]
    st.metric("Accuracy", f"{test_metrics['accuracy']:.1%}")
    st.info(
        "This accuracy-first model mostly predicts the majority class and misses most returns. "
        "Accuracy alone does not establish return-detection effectiveness or production readiness. "
        "See the executed evaluation notebook for the class-balance and cross-validation analysis."
    )

st.markdown("---")
st.markdown(
    '<div class="small-muted">E-commerce Product Return Prediction · Decision-support tool · Validate recommendations against operational outcomes.</div>',
    unsafe_allow_html=True,
)