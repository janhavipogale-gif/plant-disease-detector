"""Streamlit web app:  streamlit run streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))
from inference import Predictor  # noqa: E402

LOW_CONFIDENCE = 0.70
Image.MAX_IMAGE_PIXELS = 40_000_000

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")


@st.cache_resource(show_spinner="Loading model...")
def load_predictor():
    return Predictor()


st.title("🌿 Plant Disease Detector")
st.write("Upload a leaf photo. Best results: one leaf, filling the frame, on a plain background.")
predictor = load_predictor()

file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png", "webp"])
if file:
    try:
        image = Image.open(file)
        image.load()
    except Exception:
        st.error("That file is not a readable image.")
        st.stop()

    with st.spinner("Analysing..."):
        r = predictor.predict(image)

    st.subheader(f"Detected: {r['crop']} - {r['disease']}")
    st.write(f"Confidence: **{r['confidence']:.1%}**")
    st.progress(min(r["confidence"], 1.0))
    if r["confidence"] < LOW_CONFIDENCE:
        st.warning("Low confidence. Retake the photo, or ask a local agriculture expert before acting.")

    st.markdown("**Suggested action**")
    st.info(r["advice"])
    st.caption("General guidance only. Confirm the diagnosis and check locally approved products "
               "and label directions before spraying.")

    left, right = st.columns(2)
    left.image(r["image"], caption="Your image", width=300)
    right.image(r["overlay"], caption="Grad-CAM: red areas influenced the result most", width=300)

    st.markdown("**Top 3**")
    for name, p in r["top"]:
        st.write(f"{name}: {p:.1%}")
    st.caption(f"Analysed in {r['latency_ms']:.0f} ms")

with st.expander(f"Supported crops and conditions ({len(predictor.classes)})"):
    for c in predictor.classes:
        st.write(c.replace("___", " - ").replace("_", " "))
    st.caption("A photo of anything else will still be assigned to one of these classes.")
