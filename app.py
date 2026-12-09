import logging
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
import streamlit as st
from tensorflow.keras.models import load_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "tomato_model.h5"

# Ordered to match the 11 dataset folders in your screenshot.
CLASS_NAMES: list[str] = [
    "Bacterial Spot",
    "Early Blight",
    "Healthy",
    "Late Blight",
    "Leaf Mold",
    "Powdery Mildew",
    "Septoria Leaf Spot",
    "Spider Mites (Two-Spotted Spider Mite)",
    "Target Spot",
    "Tomato Mosaic Virus",
    "Tomato Yellow Leaf Curl Virus",
]

IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 60.0

st.set_page_config(
    page_title="Tomato Leaf Disease Classifier",
    page_icon="🍅",
    layout="centered",
)


@st.cache_resource(show_spinner="Loading trained CNN model...")
def get_model(model_path: Path):
    """Load and cache the Keras classification model once per worker."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    return load_model(model_path)


def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """Convert a PIL image to a normalized 224x224 RGB batch of shape (1, 224, 224, 3)."""
    rgb_img = pil_img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_leaf(model, img_array: np.ndarray) -> list[tuple[str, float]]:
    """Run model inference and return (class_name, percentage_confidence) sorted descending."""
    preds = model.predict(img_array, verbose=0)[0]
    if len(preds) != len(CLASS_NAMES):
        raise ValueError(
            f"Model output classes ({len(preds)}) do not match CLASS_NAMES ({len(CLASS_NAMES)})."
        )
    ranked = sorted(
        ((CLASS_NAMES[i], float(preds[i]) * 100.0) for i in range(len(CLASS_NAMES))),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked


def main() -> None:
    st.title("🍅 Tomato Plant Disease Detection")
    st.caption(
        "Upload a clear tomato leaf image to run inference with a TensorFlow/Keras CNN."
    )

    try:
        model = get_model(MODEL_PATH)
    except Exception as exc:
        logger.exception("Failed to load model")
        st.error("Unable to initialize the classification model.")
        st.info(
            "Ensure `tomato_model.h5` is placed in the project root directory before running the app."
        )
        with st.expander("Technical details"):
            st.code(str(exc))
        st.stop()

    uploaded_file = st.file_uploader(
        "Choose a tomato leaf image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )

    if uploaded_file is None:
        return

    try:
        image = Image.open(uploaded_file)
        image.verify()
        # Re-open after verify() because Pillow recommends reopening before decoding pixel data
        uploaded_file.seek(0)
        image = Image.open(uploaded_file)
    except (UnidentifiedImageError, OSError) as exc:
        st.error("The uploaded file could not be read as a valid image.")
        with st.expander("Technical details"):
            st.code(str(exc))
        return

    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    with st.spinner("Analyzing leaf image..."):
        try:
            batch = preprocess_image(image)
            ranked_predictions = predict_leaf(model, batch)
        except Exception as exc:
            logger.exception("Inference failed")
            st.error("Something went wrong while running model inference.")
            with st.expander("Technical details"):
                st.code(str(exc))
            return

    top_label, top_confidence = ranked_predictions[0]

    st.subheader("Prediction Result")
    if top_confidence < CONFIDENCE_THRESHOLD:
        st.warning(
            f"Low confidence ({top_confidence:.2f}%). Try uploading a sharper, well-lit close-up of a single tomato leaf."
        )
    elif top_label == "Healthy":
        st.success(f"Leaf appears **Healthy** ({top_confidence:.2f}% confidence).")
    else:
        st.error(f"Detected: **{top_label}** ({top_confidence:.2f}% confidence)")

    with st.expander("Top 3 Class Probabilities"):
        for label, score in ranked_predictions[:3]:
            st.write(f"- **{label}:** {score:.2f}%")


if __name__ == "__main__":
    main()