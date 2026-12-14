"""Streamlit version of the object detector, for the live demo.

Same detection code as the Flask app (model/detect.py) — this file
only does the page. Upload a photo, take one with the camera, or try
a sample photo; the result appears on its own, no button to press.
The confidence slider filters the boxes live: the model runs once
per photo (at a low threshold) and the slider only decides which
boxes to show, so dragging it does not re-run the model.

Run it from the project root:
    streamlit run streamlit_app.py
"""

import base64
import hashlib
import io
import traceback
from pathlib import Path

import streamlit as st
from PIL import Image

from model.detect import MODELS, annotate_image, detect_image, load_model

BASE = Path(__file__).resolve().parent
ACCENT = "#33566e"

# short labels so the segmented control fits on a phone
DISPLAY_LABELS = {
    "general": "General — 80 things",
    "pothole": "Pothole detector — trained by me",
}
LABEL_TO_NAME = {label: name for name, label in DISPLAY_LABELS.items()}

# sample photos in samples/ so visitors can try the demo without
# having a photo ready; each sample also picks its model
SAMPLES = [
    ("Try: dog photo", "dog.jpg", "general"),
    ("Try: street photo", "street.jpg", "general"),
    ("Try: pothole photo", "pothole.jpg", "pothole"),
]

CSS = """
<style>
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 720px; padding-top: 0; padding-bottom: 2rem;
}
[data-testid="stHeader"] { background: transparent; }
.app-header {
    background: #33566e; color: #fff;
    width: 100vw; margin-left: calc(50% - 50vw);
    padding: 30px 20px 24px; margin-bottom: 22px;
}
.app-header .inner { max-width: 720px; margin: 0 auto; padding: 0 4px; }
.app-header h1 { font-size: 26px; font-weight: 650; margin: 0; color: #fff; }
.app-header p { margin: 6px 0 0; font-size: 15px; color: #d7e2ea; max-width: 560px; }
.badges { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
    font-size: 12.5px; background: rgba(255,255,255,.14);
    border: 1px solid rgba(255,255,255,.35); color: #fff;
    padding: 3px 10px; border-radius: 999px;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #fff; border-radius: 10px;
}
/* radio choices as a segmented control */
[data-testid="stRadioGroup"] {
    display: flex !important; flex-direction: row !important;
    background: #edf1f4; border-radius: 8px; padding: 4px; gap: 4px;
}
[data-testid="stRadioGroup"] > div { flex: 1; }
label[data-testid="stRadioOption"] {
    display: flex; justify-content: center; align-items: center;
    text-align: center; height: 100%;
    padding: 8px 6px; border-radius: 6px;
    color: #4a5a66; font-size: 14px; cursor: pointer;
}
label[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {
    display: none;
}
label[data-testid="stRadioOption"] p { margin: 0; }
label[data-testid="stRadioOption"][data-selected="true"] {
    background: #fff; color: #24404f; font-weight: 600;
    box-shadow: 0 1px 3px rgba(0,0,0,.12);
}
[data-testid="stButton"] > button {
    border: 1.5px solid #b3c2cc; color: #33566e; background: #fff;
    border-radius: 8px; font-weight: 550; padding: 10px 8px;
}
[data-testid="stButton"] > button:hover {
    border-color: #33566e; color: #33566e;
}
.result { animation: fadeUp .45s ease both; }
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: none; }
}
.result img {
    width: 100%; border-radius: 8px; border: 1px solid #e0e6ea;
    display: block;
}
.found { margin: 14px 0 4px; font-size: 15px; font-weight: 600; color: #24404f; }
.det-row {
    display: flex; align-items: center; gap: 10px;
    font-size: 14px; margin: 8px 0;
}
.det-row .cls { width: 110px; color: #333; }
.bar {
    flex: 1; height: 8px; background: #e9eef1;
    border-radius: 99px; overflow: hidden;
}
.bar i {
    display: block; height: 100%; background: #33566e;
    border-radius: 99px; animation: grow .8s ease both;
}
@keyframes grow { from { width: 0; } to { width: var(--w); } }
.det-row .pct { width: 48px; text-align: right; }
.note { font-size: 13.5px; color: #666; }
.app-footer {
    text-align: center; font-size: 13px; color: #888; padding-top: 6px;
}
.app-footer a { color: #33566e; }
@media (max-width: 560px) { .app-header h1 { font-size: 22px; } }
</style>
"""

st.set_page_config(page_title="Real-time Object Detector", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """
    <div class="app-header"><div class="inner">
      <h1>Real-time Object Detector</h1>
      <p>Upload a photo or take one with your camera — the model
      draws a box around everything it finds.</p>
      <div class="badges">
        <span class="badge">YOLOv8</span>
        <span class="badge">80 everyday things</span>
        <span class="badge">+ my own pothole model</span>
      </div>
    </div></div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model(name):
    """Load a YOLO model once and keep it for every visitor."""
    return load_model(name)


def pick_sample(filename, model_name):
    data = (BASE / "samples" / filename).read_bytes()
    st.session_state.img_bytes = data
    st.session_state.img_key = hashlib.md5(data).hexdigest()
    st.session_state.model_choice = DISPLAY_LABELS[model_name]


with st.container(border=True):
    choice = st.radio(
        "Model", list(DISPLAY_LABELS.values()), key="model_choice")
    model_name = LABEL_TO_NAME[choice]

    source = st.radio(
        "Photo from", ["Upload a photo", "Take a photo with camera"],
        horizontal=True, key="photo_source",
    )
    # switching source clears the old photo so a stale result
    # from the previous source never stays on screen
    if st.session_state.get("last_source") != source:
        if "last_source" in st.session_state:
            for k in ("img_bytes", "img_key", "detections", "det_key",
                      "det_error", "last_upload_key", "image"):
                st.session_state.pop(k, None)
        st.session_state.last_source = source
    if source == "Take a photo with camera":
        uploaded = st.camera_input("Camera")
    else:
        uploaded = st.file_uploader(
            "Photo", type=["jpg", "jpeg", "png"],
            help="The result appears automatically — no button to press.")

    conf = st.slider(
        "Confidence — drag it, boxes update live",
        min_value=0.1, max_value=0.9, value=0.25, step=0.05,
    )

    cols = st.columns(len(SAMPLES))
    for col, (label, filename, sample_model) in zip(cols, SAMPLES):
        col.button(label, use_container_width=True,
                   on_click=pick_sample, args=(filename, sample_model))

# a fresh upload or camera snapshot becomes the current photo
if uploaded is not None:
    data = uploaded.getvalue()
    key = hashlib.md5(data).hexdigest()
    if key != st.session_state.get("last_upload_key"):
        st.session_state.last_upload_key = key
        st.session_state.img_bytes = data
        st.session_state.img_key = key

img_bytes = st.session_state.get("img_bytes")
if img_bytes:
    # run the model once per photo+model, at a low threshold; the
    # slider then only filters these detections
    det_key = (st.session_state.img_key, model_name)
    if st.session_state.get("det_key") != det_key:
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        st.session_state.image = image
        if model_name == "pothole" and not MODELS["pothole"][0].exists():
            st.session_state.detections = None
            st.session_state.det_error = (
                "The pothole model file (model/pothole.pt) is missing, "
                "so this model cannot run. The general model should "
                "still work.")
        else:
            with st.spinner("Looking at the photo..."):
                try:
                    get_model(model_name)
                    st.session_state.detections = detect_image(
                        image, conf=0.1, model_name=model_name)
                    st.session_state.det_error = None
                except Exception:
                    # keep the real error in the server log
                    traceback.print_exc()
                    st.session_state.detections = None
                    st.session_state.det_error = (
                        "Something went wrong loading the model. "
                        "Try again in a moment.")
        st.session_state.det_key = det_key

    with st.container(border=True):
        st.markdown("**Result**")
        if st.session_state.get("det_error"):
            st.write(st.session_state.det_error)
        else:
            shown = [d for d in st.session_state.detections
                     if d["confidence"] >= conf]
            shown.sort(key=lambda d: d["confidence"], reverse=True)
            annotated = annotate_image(st.session_state.image, shown)
            if annotated.width > 1000:
                annotated = annotated.resize(
                    (1000, round(annotated.height * 1000 / annotated.width)))
            buf = io.BytesIO()
            annotated.save(buf, "JPEG", quality=85)
            img64 = base64.b64encode(buf.getvalue()).decode()
            if shown:
                found = (f"Found {len(shown)} "
                         f"object{'s' if len(shown) > 1 else ''}")
            else:
                found = "Nothing found at this confidence"
            rows = "".join(
                f'<div class="det-row"><span class="cls">{d["label"]}</span>'
                f'<span class="bar"><i style="--w:{d["confidence"] * 100:.0f}%">'
                f'</i></span><span class="pct">{d["confidence"]:.0%}</span></div>'
                for d in shown)
            st.markdown(
                f'<div class="result">'
                f'<img src="data:image/jpeg;base64,{img64}">'
                f'<p class="found">{found}</p>{rows}</div>',
                unsafe_allow_html=True,
            )

with st.container(border=True):
    st.markdown(
        '<p class="note">Honest note: the camera option takes one '
        'photo at a time, it is not live video. The continuous live '
        'webcam version runs in the Flask app on my own computer '
        '(python app/main.py, then the /live page) — a hosted demo '
        'cannot use your camera the same way. The first prediction '
        'can also take a while, because that is when the model '
        'loads.</p>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="app-footer">Built by MD. Arafat Jamil · '
    '<a href="https://github.com/ArafatJamil254/realtime-object-detector">'
    'Source code on GitHub</a></div>',
    unsafe_allow_html=True,
)
