from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# -----------------------------------------------------------------------------
# Project paths
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "Assets"
DATA_ARCHIVE = ASSETS / "data.csv.zip"
MODEL_PATH = ASSETS / "electricity_theft_model.joblib"

st.set_page_config(
    page_title="Electricity Theft Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background:
            radial-gradient(circle at 15% 5%, rgba(37, 99, 235, .10), transparent 28%),
            radial-gradient(circle at 90% 15%, rgba(14, 165, 233, .08), transparent 25%),
            #f7f9fc;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #172554 100%);
    }
    [data-testid="stSidebar"] * { color: #e5e7eb !important; }

    .hero {
        padding: 28px 30px;
        border-radius: 22px;
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 62%, #0284c7 100%);
        color: white;
        box-shadow: 0 18px 45px rgba(15, 23, 42, .18);
        margin-bottom: 22px;
    }
    .hero .eyebrow {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        opacity: .78;
    }
    .hero h1 { margin: 6px 0 8px; font-size: 32px; line-height: 1.15; }
    .hero p { margin: 0; max-width: 820px; opacity: .88; font-size: 14px; }

    .metric-card {
        background: rgba(255,255,255,.88);
        border: 1px solid #e5e7eb;
        border-radius: 18px;
        padding: 18px 20px;
        min-height: 118px;
        box-shadow: 0 8px 28px rgba(15, 23, 42, .06);
    }
    .metric-label { color: #64748b; font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; }
    .metric-value { color: #0f172a; font-size: 27px; font-weight: 800; margin-top: 7px; }
    .metric-sub { color: #64748b; font-size: 12px; margin-top: 4px; }

    .section-title { margin: 26px 0 10px; color: #0f172a; font-size: 20px; font-weight: 800; }
    .section-note { color: #64748b; font-size: 13px; margin-bottom: 12px; }

    .risk-high, .risk-low, .info-box {
        border-radius: 14px; padding: 12px 14px; font-size: 13px; margin: 8px 0;
    }
    .risk-high { background: #fff1f2; border: 1px solid #fecdd3; color: #9f1239; }
    .risk-low { background: #ecfdf5; border: 1px solid #bbf7d0; color: #166534; }
    .info-box { background: #eff6ff; border: 1px solid #bfdbfe; color: #1e40af; }

    div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Data/model loading
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    if not DATA_ARCHIVE.exists():
        raise FileNotFoundError(f"Dataset archive not found: {DATA_ARCHIVE}")
    with zipfile.ZipFile(DATA_ARCHIVE) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("No CSV file was found inside the dataset archive.")
        with archive.open(csv_names[0]) as handle:
            return pd.read_csv(handle, low_memory=False)


def chronological_data(df: pd.DataFrame):
    date_columns = list(df.columns[2:])
    parsed = pd.to_datetime(pd.Index(date_columns), format="%Y/%m/%d", errors="coerce")
    valid = ~parsed.isna()
    date_columns = list(np.array(date_columns)[valid])
    dates = parsed[valid]
    order = np.argsort(dates.values)
    return date_columns, dates[order], np.asarray(order)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mirror the model-artifact feature contract created from the supplied notebook/data."""
    date_columns, dates, order = chronological_data(df)
    raw = df[date_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    raw = raw[:, order]

    col_median = np.nanmedian(raw, axis=0)
    col_median = np.where(np.isfinite(col_median), col_median, 0).astype(np.float32)
    filled = np.where(np.isnan(raw), col_median[None, :], raw)

    q25 = np.percentile(filled, 25, axis=1)
    q75 = np.percentile(filled, 75, axis=1)

    features = pd.DataFrame(
        {
            "mean": np.mean(filled, axis=1),
            "std": np.std(filled, axis=1),
            "median": np.median(filled, axis=1),
            "min": np.min(filled, axis=1),
            "max": np.max(filled, axis=1),
            "range": np.max(filled, axis=1) - np.min(filled, axis=1),
            "q25": q25,
            "q75": q75,
            "iqr": q75 - q25,
            "total": np.sum(filled, axis=1),
            "missing_ratio": np.mean(np.isnan(raw), axis=1),
            "zero_ratio": np.mean(filled == 0, axis=1),
            "positive_ratio": np.mean(filled > 0, axis=1),
            "mean_abs_change": np.mean(np.abs(np.diff(filled, axis=1)), axis=1),
            "std_change": np.std(np.diff(filled, axis=1), axis=1),
        }
    )

    mid = raw.shape[1] // 2
    features["first_half_mean"] = np.mean(filled[:, :mid], axis=1)
    features["second_half_mean"] = np.mean(filled[:, mid:], axis=1)

    t = np.arange(raw.shape[1], dtype=np.float32)
    tc = t - t.mean()
    denom = np.sum(tc * tc)
    features["trend_slope"] = np.sum(
        (filled - filled.mean(axis=1, keepdims=True)) * tc, axis=1
    ) / denom

    for year in (2014, 2015, 2016):
        mask = dates.year == year
        if mask.any():
            features[f"mean_{year}"] = np.mean(filled[:, mask], axis=1)

    features["p95"] = np.percentile(filled, 95, axis=1)
    features["p05"] = np.percentile(filled, 5, axis=1)
    return features


@st.cache_data(show_spinner=False)
def build_prediction_table(df: pd.DataFrame, _artifact) -> pd.DataFrame:
    features = build_features(df)
    model = _artifact["model"]
    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    result = pd.DataFrame(
        {
            "CONS_NO": df["CONS_NO"].astype(str).values,
            "Actual FLAG": df["FLAG"].astype(int).values,
            "Risk Score": probabilities,
            "Predicted FLAG": predictions,
        }
    )
    result["Risk"] = np.where(result["Risk Score"] >= 0.5, "High", "Low")
    return result


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def metric_card(label: str, value: str, sub: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_layout(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# -----------------------------------------------------------------------------
# App
# -----------------------------------------------------------------------------
try:
    artifact = load_model()
    data = load_dataset()
except Exception as exc:
    st.error(f"Project startup error: {exc}")
    st.stop()

required_columns = {"CONS_NO", "FLAG"}
missing_required = required_columns.difference(data.columns)
if missing_required:
    st.error(f"Dataset schema validation failed. Missing: {', '.join(sorted(missing_required))}")
    st.stop()

predictions = build_prediction_table(data, artifact)

with st.sidebar:
    st.markdown("## ⚡ Electricity Theft")
    st.caption("Machine-learning-assisted investigation dashboard")
    page = st.radio(
        "Navigation",
        ["Overview", "Consumer Investigation", "Data Quality", "Model Performance"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Project configuration**")
    st.caption(f"Model: {artifact['model_name'].replace('_', ' ').title()}")
    st.caption(f"Records: {len(data):,}")
    st.caption(f"Time range: {artifact['training']['date_start']} → {artifact['training']['date_end']}")
    st.caption("Prediction threshold: 0.50")

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Electricity Theft Detection System</div>
        <h1>Consumption intelligence for suspicious-case investigation</h1>
        <p>
            Explore historical electricity consumption, model-generated risk scores, data quality,
            and consumer-level evidence in one Streamlit workspace.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


if page == "Overview":
    metrics = artifact["metrics"][artifact["model_name"]]
    high_risk = int((predictions["Risk"] == "High").sum())
    actual_positive = int(predictions["Actual FLAG"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: metric_card("Consumers", f"{len(data):,}", "Historical consumer records")
    with c2: metric_card("Model flags", f"{high_risk:,}", "Predicted high-risk cases")
    with c3: metric_card("Reference flags", f"{actual_positive:,}", "Dataset FLAG = 1")
    with c4: metric_card("Recall", fmt_pct(metrics["recall"]), "Detection coverage on test set")
    with c5: metric_card("F1-score", fmt_pct(metrics["f1"]), "Balanced model metric")

    st.markdown('<div class="section-title">Risk landscape</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Use the dashboard as an investigative indicator. A prediction is not legal or operational proof of theft.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.1, 1])
    with left:
        risk_counts = predictions["Risk"].value_counts().rename_axis("Risk").reset_index(name="Consumers")
        fig = px.bar(risk_counts, x="Risk", y="Consumers", title="Predicted risk distribution", text_auto=True)
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True)
    with right:
        label_counts = predictions["Actual FLAG"].map({0: "Non-theft", 1: "Reference theft"}).value_counts()
        fig = px.pie(
            values=label_counts.values,
            names=label_counts.index,
            hole=0.58,
            title="Reference label distribution",
        )
        st.plotly_chart(chart_layout(fig, 360), use_container_width=True)

    st.markdown('<div class="section-title">Top investigation queue</div>', unsafe_allow_html=True)
    queue = predictions.sort_values("Risk Score", ascending=False).head(12).copy()
    queue["Risk Score"] = queue["Risk Score"].map(lambda x: f"{x:.1%}")
    queue = queue.drop(columns=["Predicted FLAG"])
    st.dataframe(queue, use_container_width=True, hide_index=True)


elif page == "Consumer Investigation":
    st.markdown('<div class="section-title">Consumer investigation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Select a consumer to inspect risk score and the underlying consumption profile.</div>',
        unsafe_allow_html=True,
    )

    search = st.text_input("Search consumer ID", placeholder="Enter full or partial CONS_NO")
    candidate_ids = predictions["CONS_NO"]
    if search.strip():
        matches = candidate_ids[candidate_ids.str.contains(search.strip(), case=False, regex=False)]
        candidate_ids = matches

    if len(candidate_ids) == 0:
        st.warning("No consumer matched that search.")
        st.stop()

    selected = st.selectbox("Consumer", candidate_ids.tolist(), index=0)
    row_idx = int(predictions.index[predictions["CONS_NO"] == selected][0])
    pred = predictions.loc[row_idx]
    consumer_row = data.iloc[row_idx]

    a, b, c, d = st.columns(4)
    with a: metric_card("Consumer", selected[:18] + "…" if len(selected) > 18 else selected, "CONS_NO")
    with b: metric_card("Risk score", f"{pred['Risk Score']:.1%}", pred["Risk"] + " risk")
    with c: metric_card("Reference FLAG", str(int(pred["Actual FLAG"])), "Supplied dataset label")
    with d: metric_card("Prediction", str(int(pred["Predicted FLAG"])), "Model output at 0.50")

    if pred["Risk"] == "High":
        st.markdown('<div class="risk-high"><b>High-risk indicator:</b> prioritize this consumer for human review and inspect the consumption pattern below.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="risk-low"><b>Low-risk indicator:</b> the model probability is below the current 0.50 investigation threshold.</div>', unsafe_allow_html=True)

    date_columns, dates, order = chronological_data(data)
    series = pd.to_numeric(consumer_row[date_columns], errors="coerce").to_numpy(dtype=float)[order]
    ts = pd.DataFrame({"Date": dates, "Consumption": series})
    ts["Rolling Mean"] = ts["Consumption"].rolling(30, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts["Date"], y=ts["Consumption"], mode="lines", name="Daily consumption", connectgaps=False))
    fig.add_trace(go.Scatter(x=ts["Date"], y=ts["Rolling Mean"], mode="lines", name="30-day rolling mean"))
    fig.update_layout(title="Consumption history", xaxis_title="Date", yaxis_title="Consumption")
    st.plotly_chart(chart_layout(fig, 430), use_container_width=True)

    s1, s2, s3 = st.columns(3)
    valid = ts["Consumption"].dropna()
    with s1: metric_card("Average", f"{valid.mean():.2f}", "Mean observed consumption")
    with s2: metric_card("Peak", f"{valid.max():.2f}", "Maximum observed value")
    with s3: metric_card("Missing", f"{ts['Consumption'].isna().mean():.1%}", "Missing observations")


elif page == "Data Quality":
    st.markdown('<div class="section-title">Data quality & time-series coverage</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">The supplied notebook uses CONS_NO/FLAG, date-indexed transposition, a 70% missing-value threshold, calendarization, differencing, and Kalman filtering.</div>',
        unsafe_allow_html=True,
    )

    date_columns, dates, order = chronological_data(data)
    numeric = data[date_columns].apply(pd.to_numeric, errors="coerce")
    missing_ratio = numeric.isna().mean(axis=0)
    excluded = int((missing_ratio > 0.70).sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Rows", f"{len(data):,}", "Consumer records")
    with c2: metric_card("Columns", f"{len(data.columns):,}", "Including ID and FLAG")
    with c3: metric_card("Date features", f"{len(date_columns):,}", "Consumption observations")
    with c4: metric_card(">70% missing", f"{excluded:,}", "Columns above notebook threshold")

    left, right = st.columns(2)
    with left:
        sample_missing = missing_ratio.sort_values(ascending=False).head(20).reset_index()
        sample_missing.columns = ["Date", "Missing Ratio"]
        fig = px.bar(sample_missing, x="Missing Ratio", y="Date", orientation="h", title="Highest missingness by date feature")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(chart_layout(fig, 470), use_container_width=True)
    with right:
        monthly = numeric.copy()
        monthly.columns = dates
        monthly_mean = monthly.mean(axis=0).rename("Mean Consumption").reset_index()
        monthly_mean.columns = ["Date", "Mean Consumption"]
        monthly_mean["Month"] = monthly_mean["Date"].dt.to_period("M").astype(str)
        monthly_mean = monthly_mean.groupby("Month", as_index=False)["Mean Consumption"].mean()
        fig = px.line(monthly_mean, x="Month", y="Mean Consumption", title="Average consumption trend")
        fig.update_xaxes(nticks=12)
        st.plotly_chart(chart_layout(fig, 470), use_container_width=True)

    st.markdown('<div class="info-box"><b>Data handling principle:</b> original data is kept separately from transformed representations so results remain traceable to source observations.</div>', unsafe_allow_html=True)


elif page == "Model Performance":
    st.markdown('<div class="section-title">Model performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">The artifact was trained with a stratified 80/20 holdout and class-balanced models. Accuracy is shown, but precision, recall and F1 are emphasized because the reference classes are imbalanced.</div>',
        unsafe_allow_html=True,
    )

    metrics = artifact["metrics"]
    best = metrics[artifact["model_name"]]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: metric_card("Accuracy", fmt_pct(best["accuracy"]), "Holdout test set")
    with c2: metric_card("Precision", fmt_pct(best["precision"]), "Flagged cases correct")
    with c3: metric_card("Recall", fmt_pct(best["recall"]), "Positive cases detected")
    with c4: metric_card("F1-score", fmt_pct(best["f1"]), "Precision/recall balance")
    with c5: metric_card("PR-AUC", fmt_pct(best["pr_auc"]), "Useful under imbalance")

    comparison = pd.DataFrame(metrics).T.reset_index().rename(columns={"index": "Model"})
    comparison = comparison[["Model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    comparison = comparison.rename(columns={
        "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
        "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"
    })
    st.dataframe(comparison.style.format({c: "{:.3f}" for c in comparison.columns[1:]}), use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        cm = np.array(best["confusion_matrix"])
        fig = px.imshow(cm, text_auto=True, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"], title="Confusion matrix")
        st.plotly_chart(chart_layout(fig, 400), use_container_width=True)
    with right:
        score_bins = pd.cut(predictions["Risk Score"], bins=[0, .2, .4, .6, .8, 1], include_lowest=True).value_counts().sort_index()
        fig = px.bar(x=[str(x) for x in score_bins.index], y=score_bins.values, title="Consumer risk-score bands", labels={"x": "Risk score", "y": "Consumers"}, text_auto=True)
        st.plotly_chart(chart_layout(fig, 400), use_container_width=True)

    st.markdown('<div class="info-box"><b>Interpretation:</b> the model output is an investigative indicator. Human/utility-domain verification is required before any enforcement action.</div>', unsafe_allow_html=True)


st.caption("Electricity Theft Detection System • Academic project • Built from the supplied SRS, notebook, dataset, and trained model artifact")
