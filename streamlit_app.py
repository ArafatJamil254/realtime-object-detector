"""Streamlit version of the object detector, for the live demo.

Same detection code as the Flask app (model/detect.py) — this file
only does the page. Upload a photo or take one with the camera,
pick a model, press Predict.

Run it from the project root:
    streamlit run streamlit_app.py
"""

import streamlit as st
from PIL import Image

from model.detect import MODELS, annotate_image, detect_image

st.title("Real-time Object Detector")
st.write(
    "Upload a photo (or take one with your camera) and the model "
    "draws a box around everything it finds, with a label and a "
    "confidence score. There are two models: the general one knows "
    "80 everyday things (people, cars, dogs...), and the pothole "
    "detector is one I trained myself — the general model has no "
    "pothole class, so it cannot find potholes at all."
)

# radio shows the friendly labels from MODELS; map back to the name
labels = {label: name for name, (_path, label) in MODELS.items()}
choice = st.radio("Model", list(labels))
model_name = labels[choice]

conf = st.slider(
    "Confidence — how sure the model has to be before it draws a box",
    min_value=0.1, max_value=0.9, value=0.25, step=0.05,
)

source = st.radio(
    "Photo from", ["Upload a photo", "Take a photo with camera"],
    horizontal=True,
)
if source == "Take a photo with camera":
    uploaded = st.camera_input("Camera")
else:
    uploaded = st.file_uploader("Photo", type=["jpg", "jpeg", "png"])

if st.button("Predict"):
    if uploaded is None:
        st.write("Pick a photo first, then press Predict.")
    elif not MODELS[model_name][0].exists() and model_name == "pothole":
        st.write(
            "The pothole model file (model/pothole.pt) is missing, so "
            "this model cannot run. The general model should still work."
        )
    else:
        image = Image.open(uploaded).convert("RGB")
        with st.spinner("Looking at the photo..."):
            try:
                detections = detect_image(
                    image, conf=conf, model_name=model_name)
            except Exception:
                detections = None
        if detections is None:
            st.write(
                "Something went wrong loading the model. The general "
                "model downloads its weights (about 6 MB) the first "
                "time it runs, so it needs an internet connection "
                "once — try again in a moment."
            )
        elif not detections:
            st.image(image)
            st.write("Nothing was found in this photo.")
        else:
            st.image(annotate_image(image, detections))
            st.write(f"Found {len(detections)} object(s):")
            for d in sorted(detections,
                            key=lambda d: d["confidence"], reverse=True):
                st.write(f"- {d['label']} — {d['confidence']:.0%}")

st.write(
    "Honest note: the camera option takes one photo at a time, it "
    "is not live video. The continuous live webcam version runs in "
    "the Flask app on my own computer (python app/main.py, then the "
    "/live page) — a hosted demo cannot use your camera the same "
    "way. The first prediction can also take a while, because that "
    "is when the model loads."
)
