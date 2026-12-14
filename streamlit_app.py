"""Streamlit demo for the object detector (v3).

Run from the project root: streamlit run streamlit_app.py
The Flask app, model weights and shared detection code stay unchanged.
"""

import base64
import hashlib
import io
import traceback
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageOps

from model.detect import MODELS, annotate_image, detect_image, load_model

BASE = Path(__file__).resolve().parent
INFERENCE_FLOOR = 0.10
DEFAULT_CONFIDENCE = 0.25

DISPLAY_LABELS = {
    "general": "General (COCO)",
    "pothole": "Pothole detector",
}
LABEL_TO_NAME = {label: name for name, label in DISPLAY_LABELS.items()}
MODEL_NOTES = {
    "general": "YOLOv8n pretrained on COCO: 80 everyday object classes. "
               "It has no pothole class and cannot identify every possible object.",
    "pothole": "YOLOv8n fine-tuned to detect potholes only. "
               "It is not a general object detector or a road-safety system.",
}
UPLOAD = "Upload a photo"
CAMERA = "Camera snapshot"
SAMPLE = "Sample photo"
SAMPLES = [
    ("Dog photo", "dog.jpg", "general"),
    ("Street photo", "street.jpg", "general"),
    ("Pothole photo", "pothole.jpg", "pothole"),
]
SAMPLE_MODELS = {filename: model for _, filename, model in SAMPLES}

CSS = """
<style>
.stApp { background: #f3f4f5; }
[data-testid="stHeader"] { background: #f3f4f5; }
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1060px;
    padding: 2.1rem 2rem 2.5rem;
}
[data-testid="stAppViewContainer"] { color: #252a30; }
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label { color: #252a30; }
[data-testid="stCaptionContainer"] p { color: #59636d; }
[data-testid="stMarkdownContainer"] h1 {
    font-size: 1.85rem; font-weight: 650; letter-spacing: -0.025em;
    padding-bottom: 0.1rem;
}
[data-testid="stMarkdownContainer"] h2 {
    font-size: 1.15rem; font-weight: 600;
}
[data-testid="stFileUploaderDropzone"] {
    background: #ffffff; border: 1px solid #d6dbe0; border-radius: 6px;
}
[data-testid="stFileUploaderDropzone"] * { color: #303941; }
[data-testid="stButton"] button,
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stCameraInput"] button {
    background: #ffffff; border: 1px solid #cbd2d8;
    color: #303941; border-radius: 6px; box-shadow: none;
}
[data-testid="stButton"] button:hover,
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stCameraInput"] button:hover {
    border-color: #657787; color: #303941; background: #f8f9fa;
}
.preview-frame {
    width: 100%; height: clamp(230px, 39vw, 440px);
    background: #ffffff; border: 1px solid #d6dbe0; border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    overflow: hidden; box-sizing: border-box;
}
.preview-frame img {
    width: 100%; height: 100%; object-fit: contain; display: block;
}
.preview-empty {
    text-align: center; color: #59636d; padding: 1.5rem;
    font-size: 0.95rem; line-height: 1.6;
}
.preview-empty strong { color: #303941; font-weight: 600; }
[data-testid="stDivider"] hr { border-color: #d6dbe0; }
@media (max-width: 600px) {
    .block-container, [data-testid="stMainBlockContainer"] {
        padding: 1.7rem 1rem 1.5rem;
    }
    [data-testid="stMarkdownContainer"] h1 { font-size: 1.5rem; }
}
</style>
"""


@st.cache_resource
def get_model(name):
    """Keep the original model loader and reuse its weights across reruns."""
    return load_model(name)


@st.cache_resource
def get_inference_lock():
    # The shared model helper caches YOLO instances across visitors.
    # Serialize load + prediction so two sessions do not use them at once.
    return Lock()


def clear_prediction(state):
    """Remove the previous success or error; never retain old detections."""
    for key in ("active_input_key", "prediction", "prediction_error"):
        state.pop(key, None)


def invalidate_prediction():
    clear_prediction(st.session_state)


def change_source():
    state = st.session_state
    clear_prediction(state)
    # A new widget key prevents an upload/snapshot from a former source
    # from reappearing when the visitor switches back.
    state.input_generation += 1
    if state.photo_source == SAMPLE:
        state.model_choice = DISPLAY_LABELS[SAMPLE_MODELS[state.sample_file]]


def pick_sample(filename, model_name):
    state = st.session_state
    clear_prediction(state)
    state.input_generation += 1
    state.sample_file = filename
    state.photo_source = SAMPLE
    state.model_choice = DISPLAY_LABELS[model_name]


def make_input_key(source, filename, data, model_name, generation):
    if data is None:
        return None
    return (source, filename, hashlib.sha256(data).hexdigest(),
            model_name, generation)


def sync_input(state, key):
    # Only the current input/model pair may own a cached result.
    if key is None or state.get("active_input_key") != key:
        clear_prediction(state)
        state["active_input_key"] = key


def decode_image(data):
    # Phone photos may have an EXIF rotation. Apply it before YOLO sees
    # the image so the preview and pixel coordinates use the same space.
    with Image.open(io.BytesIO(data)) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


def record_error(state, key, message, image=None, retry=False):
    state.pop("prediction", None)
    state["prediction_error"] = {
        "key": key, "message": message, "image": image, "retry": retry,
    }


def resolve_prediction(state, key, data, model_name, on_start):
    """Return only a successful result for the current image and model.

    Errors are kept separately so a slider rerun does not hammer a failing
    model. Retry clears the error and runs inference again.
    """
    sync_input(state, key)
    if key is None:
        return None
    cached = state.get("prediction")
    if cached is not None and cached["key"] == key:
        return cached
    error = state.get("prediction_error")
    if error is not None and error["key"] == key:
        return None

    try:
        image = decode_image(data)
    except Exception:
        # Detailed exception goes to the server log, not the page.
        traceback.print_exc()
        record_error(state, key, "This image could not be opened. "
                     "Please choose a valid JPG, JPEG or PNG image.")
        return None

    on_start(image)
    if model_name == "pothole" and not MODELS["pothole"][0].exists():
        record_error(state, key, "The pothole model file (model/pothole.pt) "
                     "is missing. Restore it or switch to the general model.",
                     image=image, retry=True)
        return None

    try:
        with get_inference_lock():
            get_model(model_name)
            detections = detect_image(image, conf=INFERENCE_FLOOR,
                                      model_name=model_name)
    except Exception:
        traceback.print_exc()
        record_error(state, key, "Detection could not be completed. "
                     "Please try again or choose another model/image.",
                     image=image, retry=True)
        return None

    # A result key is saved only after inference succeeds. An empty list
    # of detections is a valid success, not an inference error.
    result = {"key": key, "image": image, "detections": detections}
    state["prediction"] = result
    state.pop("prediction_error", None)
    return result


def filter_detections(detections, confidence):
    return sorted((d for d in detections if d["confidence"] >= confidence),
                  key=lambda d: d["confidence"], reverse=True)


def detection_rows(detections):
    return [
        {"Class": d["label"], "Confidence": f'{d["confidence"]:.1%}',
         "x1": d["box"][0], "y1": d["box"][1],
         "x2": d["box"][2], "y2": d["box"][3]}
        for d in detections
    ]


def show_empty_preview(slot):
    slot.markdown(
        '<div class="preview-frame"><div class="preview-empty">'
        '<strong>No image selected</strong><br>'
        'Upload a photo, take a snapshot or try a sample below.'
        '</div></div>',
        unsafe_allow_html=True,
    )


def show_image(slot, image):
    # Resize only a display copy; inference and box coordinates stay at
    # the original (EXIF-corrected) image size.
    preview = image.copy()
    preview.thumbnail((1200, 900))
    buf = io.BytesIO()
    preview.save(buf, "JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    slot.markdown(
        '<div class="preview-frame">'
        f'<img src="data:image/jpeg;base64,{encoded}" '
        'alt="Current image preview"></div>',
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Real-time Object Detector", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    state = st.session_state
    state.setdefault("input_generation", 0)
    state.setdefault("sample_file", SAMPLES[0][1])
    state.setdefault("photo_source", UPLOAD)
    state.setdefault("model_choice", DISPLAY_LABELS["general"])

    st.title("Real-time Object Detector")
    st.caption("Detect everyday objects or potholes in a photo.")

    # Reserve the top of the page for the result, then read controls below.
    # Overwrite old content before any potentially slow model operation.
    preview = st.empty()
    status = st.empty()
    show_empty_preview(preview)
    status.empty()

    st.subheader("Detection settings")
    choice = st.radio("Model", list(DISPLAY_LABELS.values()), horizontal=True,
                      key="model_choice", on_change=invalidate_prediction)
    model_name = LABEL_TO_NAME[choice]
    st.caption(MODEL_NOTES[model_name])

    source = st.radio("Input source", [UPLOAD, CAMERA, SAMPLE], horizontal=True,
                      key="photo_source", on_change=change_source)
    data = None
    filename = None
    source_error = None
    if source == UPLOAD:
        uploaded = st.file_uploader(
            "Upload image", type=["jpg", "jpeg", "png"],
            key=f"upload_{state.input_generation}",
            on_change=invalidate_prediction,
            help="Detection starts automatically after you choose an image.",
        )
        if uploaded is not None:
            data, filename = uploaded.getvalue(), uploaded.name
    elif source == CAMERA:
        captured = st.camera_input(
            "Take a photo", key=f"camera_{state.input_generation}",
            on_change=invalidate_prediction,
        )
        if captured is not None:
            data, filename = captured.getvalue(), captured.name
    else:
        filename = state.sample_file
        st.caption(f"Selected sample: {filename}")
        try:
            data = (BASE / "samples" / filename).read_bytes()
        except OSError:
            traceback.print_exc()
            source_error = "This sample photo is unavailable. Try another sample or upload an image."

    confidence = st.slider(
        "Confidence threshold", min_value=INFERENCE_FLOOR, max_value=0.90,
        value=DEFAULT_CONFIDENCE, step=0.05, key="confidence",
        help="Filters existing detections without running the model again. "
             "Higher confidence can also hide correct detections.",
    )
    st.caption("Try a sample image")
    for col, (label, sample_file, sample_model) in zip(st.columns(3), SAMPLES):
        col.button(label, use_container_width=True, on_click=pick_sample,
                   args=(sample_file, sample_model))

    st.divider()
    st.subheader("Detections")
    details = st.empty()
    # Explicitly clear the former table before loading/running another model.
    details.empty()

    key = make_input_key(source, filename, data, model_name,
                         state.input_generation)
    sync_input(state, key)

    def on_start(image):
        # A raw preview is clearly labelled while the new result is pending.
        show_image(preview, image)
        status.caption("Running detection on the current image...")
        details.caption("Waiting for the current prediction.")

    if source_error:
        status.error(source_error)
        details.caption("No prediction available.")
    elif data is None:
        status.caption("Choose an image to begin. Detection is automatic.")
        details.caption("No detections to show yet.")
    else:
        result = resolve_prediction(state, key, data, model_name, on_start)
        if result is None:
            error = state.get("prediction_error")
            if error is not None:
                if error["image"] is not None:
                    show_image(preview, error["image"])
                with status.container():
                    st.error(error["message"])
                    if error["retry"]:
                        st.caption("Unannotated input shown. No prediction available.")
                        st.button("Retry detection", on_click=invalidate_prediction)
            details.caption("No prediction available.")
        else:
            # No model call here. Slider changes redraw only the filtered boxes.
            shown = filter_detections(result["detections"], confidence)
            annotated = annotate_image(result["image"], shown)
            show_image(preview, annotated)
            status.caption(
                f"{DISPLAY_LABELS[model_name]} | {filename} | "
                f"{len(shown)} detection(s) at confidence {confidence:.2f}"
            )
            with details.container():
                if shown:
                    st.dataframe(detection_rows(shown), hide_index=True,
                                 use_container_width=True)
                    st.caption("Box coordinates are pixels in the original, "
                               "orientation-corrected image: (x1, y1) top-left, "
                               "(x2, y2) bottom-right.")
                else:
                    st.info("No objects found at this confidence. "
                            "Try lowering the threshold or using a clearer image.")

    st.divider()
    st.caption("The camera option takes one photo at a time, not live video. "
               "The separate Flask app supports repeated webcam frames "
               "(run python app/main.py, then open /live). The first prediction "
               "may take longer because the model has to load. "
               "Detections may be wrong or incomplete.")
    st.caption("Built by MD. Arafat Jamil · "
               "[Source code on GitHub](https://github.com/ArafatJamil254/realtime-object-detector)")


if __name__ == "__main__":
    main()
