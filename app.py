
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

st.set_page_config(
    page_title="Emotion Analysis",
    page_icon="🎭",
    layout="wide"
)

ARTIFACT_DIR = os.path.dirname(os.path.abspath(__file__))
MAX_LENGTH = 256
BATCH_SIZE = 32
DEVICE = torch.device("cpu")


# ---------------- MODEL ARCHITECTURE ----------------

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


# ---------------- LOAD MODEL ONCE ----------------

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


# ---------------- GENERATE TEXT EMBEDDINGS ----------------

def generate_embeddings(texts, tokenizer, encoder, progress_bar):

    all_embeddings = []

    total_batches = max(
        1,
        (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    )

    with torch.no_grad():

        for batch_number, start in enumerate(
            range(0, len(texts), BATCH_SIZE),
            start=1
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
                batch_number / total_batches,
                text=f"Generating embeddings: batch {batch_number}/{total_batches}"
            )

    return np.vstack(all_embeddings)


# ---------------- APP INTERFACE ----------------

st.title("🎭 Emotion Analysis from Transcripts")

st.write(
    "Upload a transcript CSV to predict emotions for each clip "
    "and explore emotion trends over time."
)

st.info(
    "Required CSV columns: `start_s` (clip start time in seconds) "
    "and `transcript` (clip text)."
)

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

    df["start_s"] = pd.to_numeric(
        df["start_s"],
        errors="coerce"
    )

    if df["start_s"].isna().any():
        st.error("The start_s column must contain valid numeric values.")
        st.stop()

    if (df["start_s"] < 0).any():
        st.error("Clip start times cannot be negative.")
        st.stop()

    df["transcript"] = df["transcript"].fillna("").astype(str)

    if (df["transcript"].str.strip() == "").all():
        st.error("All transcript entries are empty.")
        st.stop()

    st.success(f"CSV loaded successfully: {len(df)} clips")

    st.subheader("Uploaded Data")
    st.dataframe(df.head(10), use_container_width=True)

    if st.button("Analyze Emotions", type="primary"):

        valid_mask = df["transcript"].str.strip() != ""

        if not valid_mask.any():
            st.error("No non-empty transcripts to analyze.")
            st.stop()

        tokenizer, encoder, classifier, scaler, classes, metadata = (
            load_resources()
        )

        progress = st.progress(
            0,
            text="Starting analysis..."
        )

        try:

            valid_texts = df.loc[
                valid_mask, "transcript"
            ].tolist()

            embeddings = generate_embeddings(
                valid_texts,
                tokenizer,
                encoder,
                progress
            )

            progress.progress(
                0.90,
                text="Applying scaler and predicting emotions..."
            )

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
                    probabilities,
                    dim=1
                )

            predicted_labels = [
                classes[index]
                for index in predictions.cpu().numpy()
            ]

            result = df.copy()

            result["predicted_emotion"] = "Not predicted"
            result["confidence"] = np.nan

            result.loc[
                valid_mask, "predicted_emotion"
            ] = predicted_labels

            result.loc[
                valid_mask, "confidence"
            ] = confidence.cpu().numpy()

            result["time_min"] = result["start_s"] / 60

            st.session_state["emotion_results"] = result
            st.session_state["emotion_classes"] = classes

            progress.progress(
                1.0,
                text="Analysis completed!"
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            st.exception(error)
            st.stop()


# ---------------- DISPLAY RESULTS ----------------

if "emotion_results" in st.session_state:

    result = st.session_state["emotion_results"]
    classes = st.session_state["emotion_classes"]

    st.divider()
    st.header("Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Clips",
        len(result)
    )

    col2.metric(
        "Unique Emotions",
        result.loc[
            result["predicted_emotion"] != "Not predicted",
            "predicted_emotion"
        ].nunique()
    )

    col3.metric(
        "Average Confidence",
        f"{result['confidence'].mean():.1%}"
    )

    # Per-clip predictions

    st.subheader("Per-Clip Emotion Predictions")

    st.dataframe(
        result,
        use_container_width=True
    )

    csv_data = result.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇ Download Predictions CSV",
        data=csv_data,
        file_name="emotion_predictions.csv",
        mime="text/csv"
    )

    st.divider()

    # ---------------- 5-MINUTE EMOTION TRENDS ----------------

   
# ---------------- 5-MINUTE EMOTION TRENDS ----------------

st.subheader("Emotion Trends (5-Minute Bins)")
st.write(
    "Percentage distribution of predicted emotions "
    "across consecutive 5-minute intervals."
)

trend_data = result[
    result["predicted_emotion"] != "Not predicted"
].copy()

trend_data["time_bin"] = (
    np.floor(trend_data["start_s"] / 300) * 5
).astype(int)

# Count clips for each emotion in each time bin
trends = (
    trend_data.groupby(["time_bin", "predicted_emotion"])
    .size()
    .reset_index(name="clip_count")
)

# Calculate percentage within each time bin
bin_totals = trend_data.groupby("time_bin").size()

trends["emotion_share"] = (
    trends["clip_count"]
    / trends["time_bin"].map(bin_totals)
    * 100
)

# Create complete grid including emotions with zero clips
time_bins = sorted(trends["time_bin"].unique())

heatmap_data = pd.MultiIndex.from_product(
    [time_bins, classes],
    names=["time_bin", "predicted_emotion"]
).to_frame(index=False)

heatmap_data = heatmap_data.merge(
    trends,
    on=["time_bin", "predicted_emotion"],
    how="left"
).fillna({
    "clip_count": 0,
    "emotion_share": 0
})

heatmap_data["percentage_label"] = (
    heatmap_data["emotion_share"].map(lambda x: f"{x:.1f}%")
)

# Heatmap
base = alt.Chart(heatmap_data).encode(
    x=alt.X(
        "time_bin:O",
        title="Time Interval (minutes)",
        sort=time_bins
    ),
    y=alt.Y(
        "predicted_emotion:N",
        title="Emotion",
        sort=classes
    ),
    tooltip=[
        alt.Tooltip("time_bin:O", title="Bin Start (minutes)"),
        alt.Tooltip("predicted_emotion:N", title="Emotion"),
        alt.Tooltip("clip_count:Q", title="Number of Clips"),
        alt.Tooltip(
            "emotion_share:Q",
            title="Emotion Share (%)",
            format=".2f"
        )
    ]
)

heatmap = base.mark_rect(
    stroke="white",
    strokeWidth=2
).encode(
    color=alt.Color(
        "emotion_share:Q",
        title="Share (%)",
        scale=alt.Scale(
            scheme="viridis",
            domain=[0, 100]
        )
    )
)

labels = base.mark_text(
    fontSize=11,
    fontWeight="bold",
    color="white"
).encode(
    text="percentage_label:N"
)

st.altair_chart(
    (heatmap + labels).properties(height=450),
    use_container_width=True
)

# Detailed percentage table
st.subheader("Detailed Emotion Distribution")

st.dataframe(
    heatmap_data.rename(columns={
        "time_bin": "Bin Start (minutes)",
        "predicted_emotion": "Emotion",
        "clip_count": "Clip Count",
        "emotion_share": "Emotion Share (%)"
    })[
        [
            "Bin Start (minutes)",
            "Emotion",
            "Clip Count",
            "Emotion Share (%)"
        ]
    ].round({"Emotion Share (%)": 2}),
    use_container_width=True
)

    # ---------------- PER-CLIP EMOTION TIMELINE ----------------

    st.subheader("Per-Clip Emotion Timeline")

    timeline_data = result[
        result["predicted_emotion"] != "Not predicted"
    ].copy()

    timeline = alt.Chart(
        timeline_data
    ).mark_circle(
        size=100
    ).encode(

        x=alt.X(
            "start_s:Q",
            title="Clip Start Time (seconds)"
        ),

        y=alt.Y(
            "predicted_emotion:N",
            title="Predicted Emotion",
            sort=classes
        ),

        color=alt.Color(
            "predicted_emotion:N",
            title="Emotion"
        ),

        tooltip=[
            "start_s",
            "transcript",
            "predicted_emotion",
            alt.Tooltip(
                "confidence:Q",
                format=".2%"
            )
        ]

    ).properties(height=450)

    st.altair_chart(
        timeline,
        use_container_width=True
    )

    st.caption(
        "Confidence represents the classifier's softmax probability "
        "for its predicted class; it is not a calibrated probability."
    )
