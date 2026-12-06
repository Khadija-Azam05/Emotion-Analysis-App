import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import altair as alt

from transformers import AutoTokenizer, AutoModel


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Emotion Analysis",
    page_icon="🎭",
    layout="wide"
)

ARTIFACT_DIR = os.path.dirname(os.path.abspath(__file__))
ENCODER_NAME = "xlm-roberta-base"
MAX_LENGTH = 256
BATCH_SIZE = 32
DEVICE = torch.device("cpu")


# --------------------------------------------------
# CLASSIFIER ARCHITECTURE
# Must match the trained architecture exactly
# --------------------------------------------------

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
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# --------------------------------------------------
# LOAD MODEL AND ENCODER ONLY ONCE
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading emotion analysis model...")
def load_resources():

    with open(os.path.join(ARTIFACT_DIR, "classes.json")) as f:
        classes = json.load(f)

    with open(os.path.join(ARTIFACT_DIR, "metadata.json")) as f:
        metadata = json.load(f)

    scaler = joblib.load(
        os.path.join(ARTIFACT_DIR, "scaler.joblib")
    )

    tokenizer = AutoTokenizer.from_pretrained(
        metadata["encoder"]
    )

    encoder = AutoModel.from_pretrained(
        metadata["encoder"]
    ).to(DEVICE)

    encoder.eval()

    classifier = EmotionMLP_Advanced(
        input_size=metadata["embedding_dimension"],
        num_classes=len(classes)
    )

    state = torch.load(
        os.path.join(ARTIFACT_DIR, "emotion_classifier.pt"),
        map_location=DEVICE,
        weights_only=True
    )

    classifier.load_state_dict(state)
    classifier.to(DEVICE)
    classifier.eval()

    return tokenizer, encoder, classifier, scaler, classes, metadata


# --------------------------------------------------
# TEXT EMBEDDING
# Same XLM-R mean pooling as training
# --------------------------------------------------

def generate_embeddings(texts, tokenizer, encoder, progress_bar):

    all_embeddings = []
    total_batches = max(1, (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE)

    with torch.no_grad():

        for batch_number, start in enumerate(
            range(0, len(texts), BATCH_SIZE), start=1
        ):

            batch_texts = [
                str(text) if pd.notna(text) else ""
                for text in texts[start:start + BATCH_SIZE]
            ]

            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt"
            )

            encoded = {
                key: value.to(DEVICE)
                for key, value in encoded.items()
            }

            hidden = encoder(**encoded).last_hidden_state

            mask = encoded["attention_mask"].unsqueeze(-1).float()

            mean_embeddings = (
                (hidden * mask).sum(dim=1)
                / mask.sum(dim=1).clamp(min=1e-9)
            )

            all_embeddings.append(
                mean_embeddings.cpu().numpy()
            )

            progress_bar.progress(
                min(batch_number / total_batches, 1.0),
                text=f"Generating embeddings: batch {batch_number}/{total_batches}"
            )

    return np.vstack(all_embeddings)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🎭 Emotion Analysis from Transcripts")

st.write(
    "Upload a transcript CSV to predict emotions for each clip "
    "and explore emotion trends over time."
)

st.info(
    "Required CSV columns: `start_s` (clip start time in seconds) "
    "and `transcript` (clip text)."
)


# --------------------------------------------------
# CSV UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload transcript CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Could not read CSV: {error}")
        st.stop()

    required_columns = ["start_s", "transcript"]
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        st.error(
            "Missing required CSV column(s): "
            + ", ".join(missing_columns)
        )
        st.stop()

    if df.empty:
        st.error("The uploaded CSV contains no clips.")
        st.stop()

    if df["start_s"].isna().any():
        st.error("The start_s column contains missing values.")
        st.stop()

    df["start_s"] = pd.to_numeric(
        df["start_s"], errors="coerce"
    )

    if df["start_s"].isna().any():
        st.error("The start_s column must contain numeric values.")
        st.stop()

    if (df["start_s"] < 0).any():
        st.error("Clip start times cannot be negative.")
        st.stop()

    if df["transcript"].isna().all():
        st.error("The transcript column contains no usable text.")
        st.stop()

    df["transcript"] = df["transcript"].fillna("").astype(str)

    if (df["transcript"].str.strip() == "").all():
        st.error("All transcript entries are empty.")
        st.stop()

    st.success(f"CSV loaded successfully: {len(df)} clips")

    st.subheader("Uploaded Data")
    st.dataframe(df.head(10), use_container_width=True)

    if st.button("Analyze Emotions", type="primary"):

        if not (df["transcript"].str.strip() != "").any():
            st.error("No non-empty transcripts to analyze.")
            st.stop()

        tokenizer, encoder, classifier, scaler, classes, metadata = (
            load_resources()
        )

        progress = st.progress(0, text="Starting analysis...")

        try:
            embeddings = generate_embeddings(
                df["transcript"].tolist(),
                tokenizer,
                encoder,
                progress
            )

            progress.progress(0.90, text="Applying scaler and predicting emotions...")

            scaled_embeddings = scaler.transform(
                embeddings
            ).astype(np.float32)

            with torch.no_grad():

                inputs = torch.tensor(
                    scaled_embeddings,
                    dtype=torch.float32,
                    device=DEVICE
                )

                logits = classifier(inputs)

                probabilities = torch.softmax(logits, dim=1)

                confidence, predictions = torch.max(
                    probabilities, dim=1
                )

            predicted_labels = [
                classes[index]
                for index in predictions.cpu().numpy()
            ]

            result = df.copy()

            result["predicted_emotion"] = predicted_labels
            result["confidence"] = confidence.cpu().numpy()

            result["time_min"] = result["start_s"] / 60

            progress.progress(1.0, text="Analysis completed!")

            st.session_state["emotion_results"] = result

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            st.exception(error)
            st.stop()


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "emotion_results" in st.session_state:

    result = st.session_state["emotion_results"]

    st.divider()
    st.header("Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Clips", len(result))

    col2.metric(
        "Unique Emotions",
        result["predicted_emotion"].nunique()
    )

    col3.metric(
        "Average Confidence",
        f"{result['confidence'].mean():.1%}"
    )

    # ----------------------------------------------
    # PREDICTION TABLE
    # ----------------------------------------------

    st.subheader("Per-Clip Emotion Predictions")

    st.dataframe(
        result,
        use_container_width=True
    )

    csv_data = result.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Predictions CSV",
        data=csv_data,
        file_name="emotion_predictions.csv",
        mime="text/csv"
    )

    # ----------------------------------------------
    # EMOTION TRENDS: FIVE-MINUTE BINS
    # ----------------------------------------------

    st.divider()
    st.subheader("Emotion Trends (5-Minute Bins)")

    trend_data = result.copy()

    trend_data["time_bin"] = (
        np.floor(trend_data["start_s"] / 300) * 5
    ).astype(int)

    trends = (
        trend_data.groupby(
            ["time_bin", "predicted_emotion"]
        )
        .size()
        .reset_index(name="clip_count")
    )

    chart = alt.Chart(trends).mark_line(
        point=True
    ).encode(
        x=alt.X(
            "time_bin:Q",
            title="Time (minutes)",
            axis=alt.Axis(tickMinStep=5)
        ),
        y=alt.Y(
            "clip_count:Q",
            title="Number of Clips"
        ),
        color=alt.Color(
            "predicted_emotion:N",
            title="Emotion"
        ),
        tooltip=[
            "time_bin",
            "predicted_emotion",
            "clip_count"
        ]
    ).properties(
        height=400
    )

    st.altair_chart(chart, use_container_width=True)

    st.dataframe(
        trends.rename(columns={
            "time_bin": "Bin Start (minutes)",
            "predicted_emotion": "Emotion",
            "clip_count": "Clip Count"
        }),
        use_container_width=True
    )

    # ----------------------------------------------
    # PER-CLIP EMOTION TIMELINE
    # ----------------------------------------------

    st.divider()
    st.subheader("Per-Clip Emotion Timeline")

    timeline = alt.Chart(result).mark_circle(
        size=100
    ).encode(
        x=alt.X(
            "start_s:Q",
            title="Clip Start Time (seconds)"
        ),
        y=alt.Y(
            "predicted_emotion:N",
            title="Predicted Emotion",
            sort=classes if "classes" in locals() else None
        ),
        color=alt.Color(
            "predicted_emotion:N",
            title="Emotion"
        ),
        tooltip=[
            "start_s",
            "transcript",
            "predicted_emotion",
            alt.Tooltip("confidence:Q", format=".2%")
        ]
    ).properties(
        height=450
    )

    st.altair_chart(timeline, use_container_width=True)

    st.caption(
        "Confidence represents the classifier's softmax probability "
        "for its predicted class; it is not a calibrated probability."
    )
