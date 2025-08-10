import os
import io
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
from streamlit_drawable_canvas import st_canvas
import keras


# ---------- Config ----------
st.set_page_config(page_title="MNIST Digit Recognition", layout="wide")
RESULTS_DIR = "results"
MODELS_DIR = "models"
CNN_MODEL_PATH = os.path.join(MODELS_DIR, "mnist_cnn_model.h5")


@st.cache_resource
def load_cnn_model():
    if not os.path.exists(CNN_MODEL_PATH):
        return None
    try:
        return keras.models.load_model(CNN_MODEL_PATH)
    except Exception:
        return None


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def center_pad_and_resize(image: Image.Image, size=(28, 28)) -> Image.Image:
    image = ImageOps.grayscale(image)
    # Invert so digit is white on black if needed (MNIST style)
    img_np = np.array(image)
    if img_np.mean() > 127:  # likely white background, black digit
        image = ImageOps.invert(image)

    # Keep aspect ratio, then pad to square
    image = ImageOps.contain(image, size)
    w, h = image.size
    dim = max(w, h)
    square = Image.new("L", (dim, dim), color=0)
    square.paste(image, ((dim - w) // 2, (dim - h) // 2))
    return square.resize(size, Image.BILINEAR)


def preprocess_for_cnn(image: Image.Image) -> np.ndarray:
    img28 = center_pad_and_resize(image, (28, 28))
    arr = np.array(img28).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=-1)  # (28,28,1)
    arr = np.expand_dims(arr, axis=0)   # (1,28,28,1)
    return arr


def predict_cnn(model, image: Image.Image):
    x = preprocess_for_cnn(image)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    top3_idx = probs.argsort()[-3:][::-1]
    top3 = [(int(i), float(probs[i])) for i in top3_idx]
    return pred, top3, x[0].squeeze()


def show_image_if_exists(path: str, caption: str):
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"Not found: `{path}`. Run training to generate this plot.")


def overview_tab():
    st.subheader("Project Overview")
    st.markdown("- MNIST digits (0-9), 28x28 grayscale\n- Models: Logistic Regression and CNN\n- Training outputs saved under `results/` and `models/`.")

    cols = st.columns(2)
    with cols[0]:
        show_image_if_exists(os.path.join(RESULTS_DIR, "data_exploration.png"), "Data exploration")
        show_image_if_exists(os.path.join(RESULTS_DIR, "preprocessing_comparison.png"), "Preprocessing comparison")
    with cols[1]:
        show_image_if_exists(os.path.join(RESULTS_DIR, "data_augmentation_examples.png"), "Data augmentation examples")


def training_tab():
    st.subheader("Training & Evaluation")
    cols = st.columns(2)
    with cols[0]:
        show_image_if_exists(os.path.join(RESULTS_DIR, "training_curves.png"), "Training curves")
    with cols[1]:
        show_image_if_exists(os.path.join(RESULTS_DIR, "confusion_matrices.png"), "Confusion matrices")


def predict_tab(cnn_model):
    st.subheader("Predict a Digit")
    st.markdown("Draw a digit or upload an image. The CNN model will predict the digit.")

    left, right = st.columns(2)

    with left:
        st.write("Draw here")
        # Add a subtle border around all canvas elements
        st.markdown("<style>canvas{border:1px solid #666;border-radius:6px;}</style>", unsafe_allow_html=True)
        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=12,
            stroke_color="#FFFFFF",
            background_color="#000000",
            height=256,
            width=256,
            drawing_mode="freedraw",
            key="canvas",
        )

        if st.button("Predict drawn digit", type="primary"):
            if canvas_result.image_data is None:
                st.warning("Please draw a digit first.")
            else:
                rgba = canvas_result.image_data
                # Blank canvas guard: ensure enough non-black pixels
                gray = np.mean(rgba[:, :, :3], axis=2)
                if np.count_nonzero(gray > 10) < 100:
                    st.warning("Canvas looks blank. Please draw a digit.")
                else:
                    img = Image.fromarray((rgba[:, :, :3]).astype("uint8"))
                    pred, top3, processed = predict_cnn(cnn_model, img)
                    st.metric("Prediction (draw)", pred)
                    st.bar_chart({str(i): p for i, p in top3})
                    st.image(processed, caption="Processed 28x28", width=200)

    with right:
        uploaded = st.file_uploader("Upload a digit image (PNG/JPG)", type=["png", "jpg", "jpeg"])
        if st.button("Predict uploaded image"):
            if not uploaded:
                st.warning("Please upload an image.")
            else:
                img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
                pred, top3, processed = predict_cnn(cnn_model, img)
                st.metric("Prediction (upload)", pred)
                st.bar_chart({str(i): p for i, p in top3})
                st.image(processed, caption="Processed 28x28", width=200)


def main():
    ensure_dirs()
    st.markdown("<h1 style='text-align:center; margin-top:0;'>MNIST Digit Recognition</h1>", unsafe_allow_html=True)
    with st.sidebar:
        st.header("Models")
        cnn_model = load_cnn_model()
        if cnn_model is None:
            st.error("CNN model not found. Train first to create `models/mnist_cnn_model.h5`.")
        else:
            st.success("CNN model loaded.")

    tabs = st.tabs(["Overview", "Training", "Predict"])
    with tabs[0]:
        overview_tab()
    with tabs[1]:
        training_tab()
    with tabs[2]:
        if 'cnn_model' not in locals():
            # Should not happen, but guard just in case
            st.error("Model not loaded.")
        else:
            predict_tab(cnn_model)


if __name__ == "__main__":
    main()


