from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

from inference import predict_batch

st.set_page_config(page_title="Accident Detection", page_icon="🚨", layout="wide")

MODEL_FILE = Path(__file__).parent / "accident_model.keras"
MAX_FILES = 12

# Results from the notebook (100-image test set). Positive class for the table = Non Accident.
COMPARE = pd.DataFrame(
    {
        "Approach": ["Scratch CNN", "VGG16 transfer learning (deployed)", "VGG16 + augmentation"],
        "Train acc": [70.98, 73.82, 64.67],
        "Test acc": [53.00, 70.00, 59.00],
        "Precision": [53.00, 70.18, 59.68],
        "Recall": [100.00, 75.47, 69.81],
        "F1": [69.28, 72.73, 64.35],
    }
)
CONF = np.array([[30, 17], [13, 40]])  # rows: actual Accident / Non Accident; columns: predicted
REPORT = pd.DataFrame(
    {
        "Class": ["Accident", "Non Accident"],
        "Precision": [0.70, 0.70],
        "Recall": [0.64, 0.75],
        "F1": [0.67, 0.73],
        "Images": [47, 53],
    }
)

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg,#3b0d0d 0%,#a12a2a 100%); color: white; padding: 1.4rem 1.6rem;
       border-radius: 14px; margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0; font-size: 1.9rem;} .hero p {margin: .3rem 0 0 0; opacity: .9;}
.verdict {padding: .7rem 1rem; border-radius: 10px; font-weight: 600; margin-bottom: .4rem;}
.v-acc {background:#fbd9d9; color:#9b1c1c;} .v-ok {background:#d9f2e3; color:#116b3a;} .v-unc {background:#fff1cc; color:#8a5a00;}
</style>
<div class="hero"><h1>🚨 Accident Detection from CCTV Frames</h1>
<p>VGG16 transfer learning. Upload traffic camera frames and get an accident or no-accident call with the model's confidence.</p></div>
""",
    unsafe_allow_html=True,
)

st.warning(
    "Demo only. On the 100-image test set this model reached 70% accuracy, so it is not reliable enough for real monitoring."
)

if not MODEL_FILE.exists():
    st.error("accident_model.keras was not found next to app.py.")
    st.stop()


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from tensorflow import keras

    return keras.models.load_model(MODEL_FILE, compile=False)


model = load_model()

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Accident threshold", 0.20, 0.80, 0.50, 0.05,
                          help="A frame is called an Accident when P(Accident) is at or above this value. Lower it to catch more accidents at the cost of more false alarms.")
    margin = st.slider("Uncertain zone (+/-)", 0.0, 0.25, 0.10, 0.05,
                       help="Frames whose P(Accident) is within this distance of the threshold are labelled Uncertain.")
    st.divider()
    st.markdown("**Deployed model**: VGG16 transfer learning")
    st.markdown("- Test accuracy **70.00%**\n- Accident: precision **0.70**, recall **0.64**\n- Non Accident: precision **0.70**, recall **0.75**")
    st.caption("Inputs are converted to RGB, resized to 224 x 224 and divided by 255, as in training.")


def verdict(p_acc: float):
    if abs(p_acc - threshold) <= margin:
        return "Uncertain", "v-unc"
    return ("Accident", "v-acc") if p_acc >= threshold else ("No accident", "v-ok")


def bar(p_acc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[p_acc * 100], y=[""], orientation="h", marker_color="#dc2626", name="Accident",
                         text=[f"{p_acc * 100:.1f}%"], textposition="inside"))
    fig.add_trace(go.Bar(x=[(1 - p_acc) * 100], y=[""], orientation="h", marker_color="#16a34a", name="Non Accident",
                         text=[f"{(1 - p_acc) * 100:.1f}%"], textposition="inside"))
    fig.add_vline(x=threshold * 100, line_dash="dot", line_color="#111827")
    fig.update_layout(barmode="stack", height=110, margin=dict(l=0, r=0, t=0, b=0),
                      xaxis=dict(range=[0, 100], showticklabels=False), legend=dict(orientation="h", y=-0.5))
    return fig


tab_detect, tab_eval, tab_cmp, tab_about = st.tabs(["Detect", "Model evaluation", "Approach comparison", "How it works"])

with tab_detect:
    files = st.file_uploader(f"Upload up to {MAX_FILES} CCTV frames (JPG or PNG)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True)
    if not files:
        st.info("Upload one or more frames to get predictions. You can select several files at once.")
    else:
        if len(files) > MAX_FILES:
            st.warning(f"Only the first {MAX_FILES} images are used.")
            files = files[:MAX_FILES]
        images, names = [], []
        for f in files:
            try:
                images.append(ImageOps.exif_transpose(Image.open(f)))
                names.append(f.name)
            except Exception:  # noqa: BLE001
                st.error(f"{f.name} could not be read as an image.")
        if images:
            with st.spinner("Analysing..."):
                p_acc_all = predict_batch(model, images)
            results = [verdict(p) for p in p_acc_all]
            n_acc = sum(r[0] == "Accident" for r in results)
            n_unc = sum(r[0] == "Uncertain" for r in results)
            m1, m2, m3 = st.columns(3)
            m1.metric("Frames analysed", len(images))
            m2.metric("Accident", n_acc)
            m3.metric("Uncertain", n_unc)

            cols = st.columns(2 if len(images) > 1 else 1, gap="large")
            for i, (img, name, p) in enumerate(zip(images, names, p_acc_all)):
                with cols[i % len(cols)]:
                    with st.container(border=True):
                        st.image(img, caption=f"{name} ({img.width} x {img.height})", width="stretch")
                        label, css = results[i]
                        st.markdown(f'<div class="verdict {css}">{label}</div>', unsafe_allow_html=True)
                        st.plotly_chart(bar(float(p)), width="stretch", key=f"bar{i}")
                        if min(img.size) < 224:
                            st.caption("This image is smaller than 224 px on one side and is enlarged for the model.")

            table = pd.DataFrame({"File": names, "P(Accident)": np.round(p_acc_all, 4),
                                  "P(Non Accident)": np.round(1 - p_acc_all, 4), "Result": [r[0] for r in results]})
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button("Download results (CSV)", table.to_csv(index=False), "accident_predictions.csv", "text/csv")

with tab_eval:
    st.subheader("Deployed model on the 100-image test set")
    a, b = st.columns([1, 1], gap="large")
    with a:
        fig = go.Figure(go.Heatmap(z=CONF, x=["Pred. Accident", "Pred. Non Accident"], y=["Actual Accident", "Actual Non Accident"],
                                   text=CONF, texttemplate="%{text}", textfont={"size": 26}, colorscale="Blues",
                                   showscale=False))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.dataframe(REPORT, hide_index=True, width="stretch")
        st.markdown(
            "30 of 47 accident frames and 40 of 53 normal frames were classified correctly. "
            "The model makes 17 missed accidents and 13 false alarms, so both kinds of error are common."
        )

with tab_cmp:
    st.subheader("Three approaches tried")
    st.dataframe(COMPARE.style.format({c: "{:.2f}" for c in COMPARE.columns[1:]}), hide_index=True, width="stretch")
    fig = go.Figure()
    for col, color in (("Train acc", "#94a3b8"), ("Test acc", "#a12a2a")):
        fig.add_trace(go.Bar(name=col, x=COMPARE["Approach"], y=COMPARE[col], marker_color=color))
    fig.update_layout(barmode="group", height=340, yaxis_title="Accuracy (%)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "VGG16 transfer learning gave the best test accuracy and the smallest gap between train and test. "
        "The scratch CNN labelled every test image as Non Accident (recall 100%, accuracy 53%), so it never detected an accident. "
        "Augmentation did not help on this small dataset."
    )
    st.caption("Precision, recall and F1 in this table use Non Accident as the positive class.")

with tab_about:
    st.subheader("How it works")
    st.markdown(
        """
1. Each image is converted to RGB, resized to 224 x 224 and scaled to the 0 to 1 range.
2. A VGG16 network pre-trained on ImageNet, with a small classifier on top, outputs one number: the probability of **Non Accident**.
3. The app shows P(Accident) as one minus that number and compares it with the threshold in the sidebar.
4. Results close to the threshold are marked **Uncertain** so they are not read as firm calls.
"""
    )
    st.subheader("Data")
    st.markdown("Accident Detection from CCTV Footage: 634 training, 157 validation and 100 test images.")
    st.caption("Built by Prince Kumar Jha, IIT Roorkee Data Science Programme. Demonstration only.")
