from pathlib import Path

import streamlit as st
from PIL import Image

from inference import predict

st.set_page_config(page_title="Accident Detection from CCTV", page_icon="🚨", layout="centered")

MODEL_FILE = Path(__file__).parent / "accident_model.keras"


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    from tensorflow import keras

    return keras.models.load_model(MODEL_FILE, compile=False)


st.title("🚨 Accident Detection from CCTV Frames")
st.caption("VGG16 transfer learning model trained on the Accident Detection from CCTV Footage dataset.")

st.warning(
    "Demo only. On the 100-image test set this model reached 70% accuracy, "
    "so its predictions are not reliable enough for real monitoring."
)

if not MODEL_FILE.exists():
    st.error(
        "accident_model.keras was not found next to app.py. "
        "Run the export cell at the end of the notebook and add the file to the repository."
    )
    st.stop()

model = load_model()

with st.sidebar:
    st.header("About the model")
    st.markdown(
        "**Test set results** (100 images)\n\n"
        "- Accuracy: **70.00%**\n"
        "- Accident: precision **0.70**, recall **0.64**\n"
        "- Non Accident: precision **0.70**, recall **0.75**\n\n"
        "**Input handling**\n\n"
        "- Resized to 224 x 224, RGB\n"
        "- Pixel values divided by 255\n"
    )
    st.info(
        """The model achieves balanced performance across both classes
        (Accident recall 0.64, Non Accident recall 0.75) at 70% overall accuracy."""
    )

uploaded = st.file_uploader("Upload a CCTV frame (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded frame", use_container_width=True)

    with st.spinner("Analysing..."):
        label, p_accident, p_non_accident = predict(model, image)

    st.subheader("Result")
    if label == "Accident":
        st.error(f"Accident detected (probability {p_accident * 100:.1f}%)")
    else:
        st.success(f"No accident detected (probability {p_non_accident * 100:.1f}%)")

    c1, c2 = st.columns(2)
    c1.metric("P(Accident)", f"{p_accident * 100:.1f}%")
    c2.metric("P(Non Accident)", f"{p_non_accident * 100:.1f}%")
else:
    st.info("Upload an image to get a prediction.")
