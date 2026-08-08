import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
import cv2
import os

st.set_page_config(page_title="Digit Recognition", layout="centered")
st.title("✍️ Handwritten Digit Recognition")

# =========================
# LOAD MODEL (cached)
# =========================
@st.cache_resource
def load_model():
    if not os.path.exists("digit_model.keras"):
        return None
    m = tf.keras.models.load_model("digit_model.keras", compile=False)
    # Warm-up: eliminates slow first prediction
    dummy = np.zeros((1, 28, 28, 1))
    m.predict(dummy, verbose=0)
    return m

model = load_model()
if model is None:
    st.error("❌ Model not found! Run train.py first.")
    st.stop()

# =========================
# HELPER
# =========================
def predict_digit(img_28x28_gray):
    """Takes a (28,28) uint8 grayscale image, returns (digit, confidence)."""
    img = img_28x28_gray / 255.0
    img = img.reshape(1, 28, 28, 1)
    prediction = model.predict(img, verbose=0)
    return int(np.argmax(prediction)), float(np.max(prediction))

def show_prediction(digit, confidence):
    st.success(f"🎯 Predicted Digit: **{digit}**")
    st.progress(confidence, text=f"Confidence: {confidence*100:.1f}%")

# =========================
# DRAWING CANVAS
# =========================
st.subheader("✏️ Draw a digit (0–9)")

canvas_result = st_canvas(
    fill_color="white",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None and np.max(canvas_result.image_data) > 0:
    if st.button("🔍 Predict Drawn Digit"):
        img = canvas_result.image_data.astype('uint8')
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        img = cv2.resize(img, (28, 28))
        digit, confidence = predict_digit(img)
        show_prediction(digit, confidence)

# =========================
# UPLOAD IMAGE
# =========================
st.divider()
st.subheader("📁 Upload a digit image")

uploaded_file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img_pil = Image.open(uploaded_file).convert("L")
    st.image(img_pil, caption="Uploaded Image", width=150)

    img = np.array(img_pil)

    # Invert if background is white
    if np.mean(img) > 127:
        img = 255 - img

    img = cv2.resize(img, (128, 128))  # bigger before threshold

    # ✅ NEW: Blur first to kill background noise
    img = cv2.GaussianBlur(img, (5, 5), 0)

    # ✅ NEW: Adaptive threshold (handles uneven lighting & noisy bg)
    img = cv2.adaptiveThreshold(
        img, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=31,   # large block handles background writing
        C=-10
    )

    # ✅ NEW: Morphological close — fills gaps in the digit strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        st.error("❌ No digit detected. Try a clearer image.")
    else:
        # ✅ NEW: Pick contour closest to image center (not just largest)
        # This avoids picking background text at the edges
        h, w = img.shape
        cx, cy = w // 2, h // 2

        def dist_to_center(c):
            x, y, cw, ch = cv2.boundingRect(c)
            return abs((x + cw//2) - cx) + abs((y + ch//2) - cy)

        # Filter tiny contours (noise), then pick most centered
        big_contours = [c for c in contours if cv2.contourArea(c) > 100]
        if not big_contours:
            st.error("❌ No digit detected. Try a clearer image.")
            st.stop()

        c = min(big_contours, key=dist_to_center)
        x, y, cw, ch = cv2.boundingRect(c)

        digit_crop = img[y:y+ch, x:x+cw]
        digit_crop = cv2.copyMakeBorder(digit_crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=0)
        digit_crop = cv2.resize(digit_crop, (28, 28))

        digit, confidence = predict_digit(digit_crop)
        show_prediction(digit, confidence)

st.divider()
st.markdown("Developed by Sivakumar K S | AI Project")