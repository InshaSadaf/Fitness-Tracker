"""Interactive demo: upload a MetaMotion recording (or pick a sample) and see the
predicted exercise, confidence and counted reps.

Run:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import load_config, path  # noqa: E402
from src.data.make_dataset import parse_filename, process_recording  # noqa: E402
from src.models.count_repetitions import count_reps, find_rep_peaks, load_rep_params  # noqa: E402
from src.models.predict_model import ModelNotFoundError, load_artifact, predict_recording  # noqa: E402

st.set_page_config(page_title="Fitness Tracker", page_icon="🏋️", layout="wide")
st.title("🏋️ Barbell exercise classifier & rep counter")
st.caption("Wrist-worn accelerometer + gyroscope → exercise type and number of repetitions")


@st.cache_resource(show_spinner="First start on this server: building features and training the model (a few seconds)…")
def get_artifact():
    try:
        return load_artifact()
    except ModelNotFoundError:
        # Fresh deployment (e.g. Streamlit Community Cloud): no model file is committed, so rebuild it
        # from the raw data with the model selected by the last full evaluation.
        from src.pipeline.run_pipeline import bootstrap

        bootstrap()
        load_artifact.cache_clear()
        return load_artifact()


artifact = get_artifact()

m = artifact["metrics"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Model", m["model"].replace("_", " "))
c2.metric("Accuracy, unseen person", f"{m['lopo_cv_accuracy_tuned']:.1%}")
c3.metric("Random-split accuracy", f"{m['random_split_accuracy']:.1%}", help="Optimistic — same sets in train and test")
c4.metric("Features", m["n_features"])

st.divider()
source = st.radio("Input", ["Pick a sample recording", "Upload my own CSVs"], horizontal=True)

acc_df = gyr_df = None
truth = None
if source == "Pick a sample recording":
    raw = path("raw_data")
    pairs = {}
    for acc in sorted(raw.glob("*Accelerometer*.csv")):
        gyr = Path(str(acc).replace("Accelerometer_12.500Hz", "Gyroscope_25.000Hz"))
        if gyr.exists():
            pairs[acc.name.split("_MetaWear")[0] + " · " + acc.name.split("_")[2][:19]] = (acc, gyr)
    choice = st.selectbox("Recording", list(pairs))
    acc_path, gyr_path = pairs[choice]
    acc_df, gyr_df = pd.read_csv(acc_path), pd.read_csv(gyr_path)
    meta = parse_filename(acc_path)
    truth = meta
    st.caption("Note: sample recordings were part of the training data.")
else:
    u1, u2 = st.columns(2)
    acc_file = u1.file_uploader("Accelerometer CSV", type="csv")
    gyr_file = u2.file_uploader("Gyroscope CSV", type="csv")
    if acc_file and gyr_file:
        acc_df, gyr_df = pd.read_csv(acc_file), pd.read_csv(gyr_file)

if acc_df is not None and st.button("Analyse", type="primary"):
    try:
        res = predict_recording(acc_df, gyr_df)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    r1, r2, r3 = st.columns(3)
    r1.metric("Exercise", res["exercise"].upper())
    r2.metric("Confidence", f"{res['confidence']:.1%}")
    r3.metric("Repetitions", "—" if res["repetitions"] is None else res["repetitions"])
    if truth:
        expected = load_config()["reps"]["expected"].get(truth["category"])
        st.info(
            f"Ground truth from file name: **{truth['label']}** ({truth['category']})"
            + (f" — protocol: {expected} reps" if expected else "")
        )

    left, right = st.columns([2, 1])
    signal = process_recording(acc_df, gyr_df)
    if res["exercise"] != "rest":
        p = load_rep_params()[res["exercise"]]
        _, filtered = count_reps(signal, p["column"], p["cutoff"], p.get("prominence", 0.0))
        peaks = find_rep_peaks(filtered.to_numpy(), p.get("prominence", 0.0))
        fig, ax = plt.subplots(figsize=(9, 3))
        t = (filtered.index - filtered.index[0]).total_seconds()
        ax.plot(t, signal[p["column"]] if p["column"] in signal else filtered, alpha=0.3, label="raw")
        ax.plot(t, filtered, label=f"low-pass {p['cutoff']} Hz")
        ax.plot(t[peaks], filtered.iloc[peaks], "o", color="crimson", label="rep")
        ax.set_xlabel("seconds")
        ax.set_title(f"Signal used for counting: {p['column']}")
        ax.legend(frameon=False)
        left.pyplot(fig)
    prob = pd.Series(res["probabilities"]).sort_values()
    right.bar_chart(prob, horizontal=True)

with st.expander("How it works"):
    st.markdown(
        """
1. Accelerometer (12.5 Hz) and gyroscope (25 Hz) are aligned on a 200 ms grid.
2. A Butterworth low-pass filter removes jitter; magnitudes, 1 s rolling stats and
   2.8 s FFT features are computed per window.
3. The classifier scores every window; probabilities are averaged over the recording.
4. Reps = peaks in a strongly low-passed signal, with signal and cutoff tuned per exercise.

Accuracy is reported on **participants the model never saw** (leave-one-participant-out),
which is what a new user would experience.
"""
    )
