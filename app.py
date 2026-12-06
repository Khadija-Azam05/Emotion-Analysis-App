"""
Transcript-Based Emotion Analysis Dashboard
-------------------------------------------
Streamlit app that predicts emotions for transcript clips using a trained
XLM-RoBERTa encoder (attention-mask mean pooling) + EmotionMLP_Advanced head.

Required files (same folder as this app.py):
    emotion_classifier.pt, scaler.joblib, classes.json, metadata.json

Run with:  streamlit run app.py
"""

import html
import io
import json
import math
import textwrap
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "emotion_classifier.pt"
SCALER_PATH = BASE_DIR / "scaler.joblib"
CLASSES_PATH = BASE_DIR / "classes.json"
METADATA_PATH = BASE_DIR / "metadata.json"

BATCH_SIZE = 32
BIN_SECONDS = 300  # five minutes
NO_TRANSCRIPT_LABEL = "No transcript"
REQUIRED_COLUMNS = ["start_s", "transcript"]

st.set_page_config(
    page_title="Transcript Emotion Analysis",
    page_icon="🎭",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Model definition (must match the trained architecture exactly)
# ---------------------------------------------------------------------------
class EmotionMLP_Advanced(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.network(x)


# ---------------------------------------------------------------------------
# Helpers for loading artifacts
# ---------------------------------------------------------------------------
def find_meta_value(obj, keys, default=None):
    """Search a (possibly nested) metadata dict for the first matching key."""
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] is not None:
                return obj[k]
        for v in obj.values():
            found = find_meta_value(v, keys, None)
            if found is not None:
                return found
    return default


def load_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # e.g. {"classes": [...]} or {"0": "anger", "1": "joy"}
        if "classes" in data and isinstance(data["classes"], list):
            data = data["classes"]
        else:
            data = [v for _, v in sorted(data.items(), key=lambda kv: int(kv[0]))]
    return [str(c) for c in data]


def extract_state_dict(obj):
    """Return a plain state dict, even if it was saved inside a wrapper dict."""
    if isinstance(obj, dict):
        for key in ("model_state_dict", "state_dict", "classifier_state_dict"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load tokenizer, encoder, classifier, scaler, classes and metadata once."""
    missing = [
        p.name
        for p in (MODEL_PATH, SCALER_PATH, CLASSES_PATH, METADATA_PATH)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required file(s) next to app.py: " + ", ".join(missing)
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    classes = load_classes(CLASSES_PATH)

    encoder_name = find_meta_value(
        metadata,
        ["encoder", "encoder_name", "model_name", "base_model", "embedding_model"],
        "xlm-roberta-base",
    )
    max_len = int(
        find_meta_value(
            metadata, ["max_length", "max_seq_length", "max_len", "max_sequence_length"], 256
        )
    )

    scaler = joblib.load(SCALER_PATH)

    try:
        raw_state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except Exception:
        raw_state = torch.load(MODEL_PATH, map_location="cpu")
    state_dict = extract_state_dict(raw_state)

    input_size = int(state_dict["network.0.weight"].shape[1])
    n_out = int(state_dict["network.6.weight"].shape[0])
    if n_out != len(classes):
        raise ValueError(
            f"classes.json has {len(classes)} classes but the classifier outputs {n_out}."
        )

    scaler_features = getattr(scaler, "n_features_in_", input_size)
    if int(scaler_features) != input_size:
        raise ValueError(
            f"Scaler expects {scaler_features} features but classifier expects {input_size}."
        )

    classifier = EmotionMLP_Advanced(input_size, len(classes))
    classifier.load_state_dict(state_dict)
    classifier.eval()

    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    encoder = AutoModel.from_pretrained(encoder_name)
    encoder.eval()

    return {
        "tokenizer": tokenizer,
        "encoder": encoder,
        "classifier": classifier,
        "scaler": scaler,
        "classes": classes,
        "metadata": metadata,
        "encoder_name": encoder_name,
        "max_len": max_len,
        "input_size": input_size,
    }


# ---------------------------------------------------------------------------
# CSV validation
# ---------------------------------------------------------------------------
def read_and_validate_csv(uploaded_file):
    """Read the uploaded CSV and validate required columns. Raises ValueError."""
    raw = uploaded_file.getvalue()
    try:
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded CSV file is empty.")
    except pd.errors.ParserError as e:
        raise ValueError(f"Could not parse the CSV file: {e}")

    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(f"`{c}`" for c in missing)
            + f". Columns found: {', '.join(df.columns) if len(df.columns) else 'none'}."
        )

    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise ValueError("The CSV contains no data rows.")

    start = pd.to_numeric(df["start_s"], errors="coerce")
    invalid = start.isna() | ~np.isfinite(start.fillna(np.nan).astype(float))
    if invalid.any():
        rows = (df.index[invalid] + 2).tolist()[:5]  # +2 = header line + 1-based
        raise ValueError(
            f"`start_s` must be numeric. {int(invalid.sum())} invalid or empty value(s), "
            f"e.g. at CSV line(s): {rows}."
        )
    if (start < 0).any():
        rows = (df.index[start < 0] + 2).tolist()[:5]
        raise ValueError(
            f"`start_s` must be non-negative. {int((start < 0).sum())} negative value(s), "
            f"e.g. at CSV line(s): {rows}."
        )
    return df


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def predict_probabilities(texts, art, progress_bar):
    """
    Return an (n_texts, n_classes) probability array.
    Rows with empty text stay NaN. Texts are processed in length-sorted
    batches of 32 (less padding = faster on CPU); original order is restored.
    """
    tokenizer = art["tokenizer"]
    encoder = art["encoder"]
    classifier = art["classifier"]
    scaler = art["scaler"]
    max_len = art["max_len"]
    n_classes = len(art["classes"])

    probs = np.full((len(texts), n_classes), np.nan, dtype=np.float32)
    valid_idx = [i for i, t in enumerate(texts) if t]
    if not valid_idx:
        progress_bar.progress(1.0, text="No non-empty transcripts to analyze.")
        return probs

    order = sorted(valid_idx, key=lambda i: len(texts[i]))
    n_batches = math.ceil(len(order) / BATCH_SIZE)

    for b in range(n_batches):
        ids = order[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        batch_texts = [texts[i] for i in ids]

        with torch.no_grad():
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            hidden = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = pooled.cpu().numpy()

            scaled = scaler.transform(emb)
            logits = classifier(torch.tensor(scaled, dtype=torch.float32))
            batch_probs = torch.softmax(logits, dim=1).cpu().numpy()

        probs[ids] = batch_probs
        progress_bar.progress(
            (b + 1) / n_batches,
            text=f"Embedding and predicting: batch {b + 1} of {n_batches}",
        )
    return probs


def build_results(df, art, progress_bar):
    """Run the model and build the full results and analysis dataframes."""
    classes = art["classes"]
    start_numeric = pd.to_numeric(df["start_s"]).astype(float)
    texts = df["transcript"].fillna("").astype(str).str.strip().tolist()

    probs = predict_probabilities(texts, art, progress_bar)

    valid = ~np.isnan(probs).any(axis=1)
    pred_idx = np.full(len(df), -1, dtype=int)
    pred_idx[valid] = probs[valid].argmax(axis=1)

    predicted = np.where(
        valid, np.array(classes + [NO_TRANSCRIPT_LABEL], dtype=object)[pred_idx], NO_TRANSCRIPT_LABEL
    )
    confidence = np.where(valid, np.nanmax(np.where(valid[:, None], probs, 0.0), axis=1), np.nan)

    # Full output keeps every original uploaded column.
    out = df.copy()
    out["predicted_emotion"] = predicted
    out["confidence"] = np.round(confidence, 4)  # max softmax score, 0-1
    out["confidence_pct"] = np.round(confidence * 100, 2)  # same score as a percentage
    for j, c in enumerate(classes):
        out[f"prob_{c}"] = np.round(probs[:, j], 4)

    # Clean frame used for charts (only clips that were actually predicted).
    analysis = pd.DataFrame(
        {
            "start_s": start_numeric,
            "transcript": texts,
            "predicted_emotion": predicted,
            "confidence": confidence,
        }
    )
    analysis = analysis[valid].reset_index(drop=True)
    return out, analysis, int((~valid).sum())


# ---------------------------------------------------------------------------
# Five-minute emotion trends
# ---------------------------------------------------------------------------
def compute_time_bins(analysis, classes):
    """
    Percentages are computed WITHIN each five-minute bin:
        pct = clips with emotion in bin / total predicted clips in bin * 100
    Returns (labels, counts_df, pct_df, totals, long_table).
    """
    bin_idx = (analysis["start_s"] // BIN_SECONDS).astype(int)
    first, last = int(bin_idx.min()), int(bin_idx.max())
    all_bins = list(range(first, last + 1))  # consecutive, includes empty bins

    counts = pd.crosstab(bin_idx, analysis["predicted_emotion"])
    counts = counts.reindex(index=all_bins, columns=classes, fill_value=0)

    totals = counts.sum(axis=1)
    pct = counts.div(totals.replace(0, np.nan), axis=0).mul(100).fillna(0.0)

    labels = [f"{b * 5}–{b * 5 + 5} min" for b in all_bins]
    counts.index = labels
    pct.index = labels
    totals.index = labels

    rows = []
    for lab in labels:
        for emo in classes:
            rows.append(
                {
                    "time_interval": lab,
                    "emotion": emo,
                    "clip_count": int(counts.loc[lab, emo]),
                    "clips_in_interval": int(totals.loc[lab]),
                    "emotion_percentage": round(float(pct.loc[lab, emo]), 2),
                }
            )
    long_table = pd.DataFrame(rows)
    return labels, counts, pct, totals, long_table


def make_heatmap(labels, counts, pct, totals, classes):
    z = pct.T.loc[classes].values  # rows = emotions, cols = time bins
    count_matrix = counts.T.loc[classes].values
    total_matrix = np.tile(totals.values, (len(classes), 1))
    customdata = np.dstack([count_matrix, total_matrix])

    show_text = len(labels) <= 30
    text = np.where(z >= 0.5, np.char.add(np.round(z, 0).astype(int).astype(str), "%"), "")

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=classes,
            customdata=customdata,
            zmin=0,
            zmax=100,
            colorscale="Viridis",
            xgap=2,
            ygap=2,
            text=text if show_text else None,
            texttemplate="%{text}" if show_text else None,
            hovertemplate=(
                "<b>Emotion:</b> %{y}<br>"
                "<b>Interval:</b> %{x}<br>"
                "<b>Clips:</b> %{customdata[0]} of %{customdata[1]}<br>"
                "<b>Percentage:</b> %{z:.1f}%<extra></extra>"
            ),
            colorbar=dict(title="Emotion %", ticksuffix="%"),
        )
    )
    fig.update_layout(
        height=max(380, 38 * len(classes) + 160),
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="Five-minute interval", type="category", categoryorder="array",
                   categoryarray=labels),
        yaxis=dict(title="Emotion", autorange="reversed", categoryorder="array",
                   categoryarray=classes),
    )
    return fig


# ---------------------------------------------------------------------------
# Per-clip timeline
# ---------------------------------------------------------------------------
def make_timeline(analysis, classes):
    data = analysis.copy()
    class_pos = {c: i for i, c in enumerate(classes)}
    data["emotion_pos"] = data["predicted_emotion"].map(class_pos)
    data["transcript_hover"] = data["transcript"].apply(
        lambda t: "<br>".join(textwrap.wrap(html.escape(t[:300] + ("…" if len(t) > 300 else "")), 60))
    )
    data["confidence_pct"] = (data["confidence"] * 100).round(1)

    palette = px.colors.qualitative.Dark24
    color_map = {c: palette[i % len(palette)] for i, c in enumerate(classes)}

    fig = px.scatter(
        data,
        x="start_s",
        y="emotion_pos",
        color="predicted_emotion",
        color_discrete_map=color_map,
        category_orders={"predicted_emotion": classes},
        custom_data=["start_s", "transcript_hover", "predicted_emotion", "confidence_pct"],
    )
    fig.update_traces(
        marker=dict(size=10, line=dict(width=0.5, color="white")),
        hovertemplate=(
            "<b>Start:</b> %{customdata[0]:.1f} s<br>"
            "<b>Emotion:</b> %{customdata[2]}<br>"
            "<b>Confidence:</b> %{customdata[3]}%<br>"
            "<b>Transcript:</b> %{customdata[1]}<extra></extra>"
        ),
    )
    fig.update_layout(
        height=max(420, 36 * len(classes) + 160),
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="Clip start time (seconds)"),
        yaxis=dict(
            title="Predicted emotion",
            tickmode="array",
            tickvals=list(range(len(classes))),
            ticktext=classes,
            autorange="reversed",
        ),
        legend_title_text="Emotion",
    )
    return fig


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def render_sidebar(art):
    with st.sidebar:
        st.header("How to use")
        st.markdown(
            "1. Upload a CSV with columns `start_s` and `transcript`.\n"
            "2. Check the preview.\n"
            "3. Click **Analyze Emotions**.\n"
            "4. Explore the results and download the CSV."
        )
        st.divider()
        st.subheader("Model")
        st.markdown(
            f"- **Encoder:** `{art['encoder_name']}`\n"
            f"- **Pooling:** attention-mask mean\n"
            f"- **Max length:** {art['max_len']}\n"
            f"- **Embedding dim:** {art['input_size']}\n"
            f"- **Classifier:** EmotionMLP_Advanced (256 → 128)\n"
            f"- **Classes:** {len(art['classes'])}"
        )
        with st.expander("Emotion classes (model order)"):
            st.write(", ".join(art["classes"]))


CONFIDENCE_EDGES = [0, 20, 40, 60, 80, 100.0001]
CONFIDENCE_LABELS = ["0–20%", "20–40%", "40–60%", "60–80%", "80–100%"]


def compute_confidence_distribution(analysis):
    """Count clips per confidence range (lower edge inclusive, 100% included in the top range)."""
    conf_pct = analysis["confidence"] * 100
    ranges = pd.cut(
        conf_pct,
        bins=CONFIDENCE_EDGES,
        labels=CONFIDENCE_LABELS,
        right=False,
        include_lowest=True,
    )
    counts = ranges.value_counts().reindex(CONFIDENCE_LABELS, fill_value=0)
    table = pd.DataFrame(
        {
            "confidence_range": CONFIDENCE_LABELS,
            "clip_count": counts.values.astype(int),
            "percentage_of_clips": np.round(counts.values / len(analysis) * 100, 2),
        }
    )
    return table


def render_confidence_section(analysis):
    st.header("3. Prediction Confidence Analysis")
    st.info(
        "Confidence represents the classifier's maximum softmax score. It is not necessarily a "
        "calibrated probability and should not be interpreted as a guarantee that the "
        "prediction is correct."
    )

    conf = analysis["confidence"] * 100
    m1, m2, m3 = st.columns(3)
    m1.metric("Average confidence", f"{conf.mean():.1f}%")
    m2.metric("Highest confidence", f"{conf.max():.1f}%")
    m3.metric("Lowest confidence", f"{conf.min():.1f}%")

    table = compute_confidence_distribution(analysis)
    chart_col, table_col = st.columns([3, 2])

    with chart_col:
        fig = px.bar(
            table,
            x="confidence_range",
            y="clip_count",
            text=[
                f"{n} ({p:.1f}%)"
                for n, p in zip(table["clip_count"], table["percentage_of_clips"])
            ],
            custom_data=["percentage_of_clips"],
            labels={"confidence_range": "Confidence range", "clip_count": "Number of clips"},
        )
        fig.update_traces(
            textposition="outside",
            marker_color="#3b6ea8",
            hovertemplate=(
                "<b>Range:</b> %{x}<br><b>Clips:</b> %{y}<br>"
                "<b>Share of clips:</b> %{customdata[0]:.1f}%<extra></extra>"
            ),
        )
        fig.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=30, b=10),
            xaxis=dict(categoryorder="array", categoryarray=CONFIDENCE_LABELS),
            yaxis=dict(title="Number of clips", rangemode="tozero"),
            uniformtext_minsize=10,
        )
        fig.update_yaxes(range=[0, max(1, int(table["clip_count"].max())) * 1.2])
        st.plotly_chart(fig, use_container_width=True)

    with table_col:
        st.markdown("**Confidence distribution table**")
        display = table.rename(
            columns={
                "confidence_range": "Confidence range",
                "clip_count": "Clips",
                "percentage_of_clips": "% of clips",
            }
        )
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption(f"Total analyzed clips: {len(analysis)}")


def render_results(results_df, analysis, n_skipped, classes):
    st.header("2. Prediction Results")

    total_clips = len(results_df)
    avg_conf = float(analysis["confidence"].mean()) if len(analysis) else float("nan")
    unique_emotions = int(analysis["predicted_emotion"].nunique())

    c1, c2, c3 = st.columns(3)
    c1.metric("Total clips", total_clips)
    c2.metric("Unique predicted emotions", unique_emotions)
    c3.metric("Average confidence", f"{avg_conf * 100:.1f}%" if len(analysis) else "n/a")

    if n_skipped:
        st.warning(
            f"{n_skipped} clip(s) had an empty transcript and were not analyzed. "
            f"They are labeled “{NO_TRANSCRIPT_LABEL}” in the table and excluded from the charts."
        )

    st.subheader("Per-clip predictions")
    front = ["start_s", "transcript", "predicted_emotion", "confidence_pct", "confidence"]
    other = [c for c in results_df.columns if c not in front]
    st.dataframe(results_df[front + other], use_container_width=True, height=380)

    st.download_button(
        "⬇️ Download predictions (CSV)",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="emotion_predictions.csv",
        mime="text/csv",
    )

    if analysis.empty:
        st.info("No clips with transcripts were analyzed, so charts are not available.")
        return

    # ---- Confidence analysis --------------------------------------------------
    render_confidence_section(analysis)

    # ---- Five-minute trends -------------------------------------------------
    st.header("4. Emotion Trends (Five-Minute Bins)")
    st.caption(
        "Each cell shows the percentage of clips with that emotion **within the same "
        "five-minute interval** (not across the whole episode). Each interval sums to 100%."
    )
    labels, counts, pct, totals, long_table = compute_time_bins(analysis, classes)
    st.plotly_chart(make_heatmap(labels, counts, pct, totals, classes), use_container_width=True)

    sums = pct.sum(axis=1)[totals > 0]
    if len(sums) and np.allclose(sums.values, 100.0, atol=0.5):
        st.caption("✅ Check passed: percentages in every non-empty interval sum to ≈100%.")
    elif len(sums):
        st.caption("⚠️ Percentage check: some intervals do not sum to 100%.")

    with st.expander("Detailed table: interval, emotion, clip count, percentage", expanded=False):
        st.dataframe(long_table, use_container_width=True, height=360)
        st.download_button(
            "⬇️ Download trend table (CSV)",
            data=long_table.to_csv(index=False).encode("utf-8"),
            file_name="emotion_trends_5min.csv",
            mime="text/csv",
            key="trend_download",
        )

    # ---- Timeline -------------------------------------------------------------
    st.header("5. Per-Clip Emotion Timeline")
    st.caption("One point per clip. Hover to see start time, transcript, emotion and confidence.")
    st.plotly_chart(make_timeline(analysis, classes), use_container_width=True)


def main():
    st.title("🎭 Transcript Emotion Analysis")
    st.write(
        "Predict emotions from transcript clips with a trained XLM-RoBERTa encoder "
        "and neural network classifier."
    )

    # Load model artifacts once (cached across reruns and sessions).
    try:
        with st.spinner("Loading model (first run may take a minute)…"):
            art = load_artifacts()
    except Exception as e:
        st.error(f"Could not load the model artifacts: {e}")
        st.stop()

    classes = art["classes"]
    render_sidebar(art)

    st.header("1. Upload Transcript CSV")
    st.info("Required columns: `start_s` (clip start time in seconds, ≥ 0) and `transcript` (text).")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded is None:
        st.session_state.pop("results", None)
        st.session_state.pop("results_key", None)
        st.stop()

    file_key = f"{uploaded.name}-{uploaded.size}"

    try:
        df = read_and_validate_csv(uploaded)
    except ValueError as e:
        st.error(str(e))
        st.session_state.pop("results", None)
        st.session_state.pop("results_key", None)
        st.stop()

    st.success(f"Loaded **{len(df)}** clips from `{uploaded.name}`.")
    st.metric("Total uploaded clips", len(df))
    st.subheader("Preview (first rows)")
    st.dataframe(df.head(10), use_container_width=True)

    # Drop stale results if a different file was uploaded.
    if st.session_state.get("results_key") != file_key:
        st.session_state.pop("results", None)

    if st.button("Analyze Emotions", type="primary"):
        progress = st.progress(0.0, text="Starting…")
        try:
            results_df, analysis, n_skipped = build_results(df, art, progress)
            st.session_state["results"] = (results_df, analysis, n_skipped)
            st.session_state["results_key"] = file_key
            progress.empty()
        except Exception as e:
            progress.empty()
            st.error(f"Analysis failed: {e}")

    if "results" in st.session_state and st.session_state.get("results_key") == file_key:
        results_df, analysis, n_skipped = st.session_state["results"]
        render_results(results_df, analysis, n_skipped, classes)


main()
