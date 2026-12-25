
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢"
)

st.title("Handwritten Digit Recognition")
st.write("Upload an image containing one handwritten digit (0–9).")


# Load trained CNN
@st.cache_resource
def load_digit_model():
    return tf.keras.models.load_model("digit_model.keras")


model = load_digit_model()


# Preprocess uploaded image

def preprocess_image(image):

    # Convert to grayscale
    gray = cv2.cvtColor(
        np.array(image.convert("RGB")),
        cv2.COLOR_RGB2GRAY
    )

    height, width = gray.shape

    # Reduce small image noise
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Separate dark handwriting from the paper
    threshold_value, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Detect long horizontal notebook lines
    kernel_width = max(25, width // 3)

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_width, 1)
    )

    lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    # Remove notebook lines but preserve dark ink strokes
    dark_cutoff = max(45, min(100, threshold_value * 0.65))

    remove_mask = (lines > 0) & (gray > dark_cutoff)

    cleaned = binary.copy()
    cleaned[remove_mask] = 0

    # Remove tiny noise components
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cleaned, 8
    )

    digit_mask = np.zeros_like(cleaned)

    for i in range(1, count):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= max(3, int(height * width * 0.00001)):
            digit_mask[labels == i] = 255

    # Find digit boundaries
    points = cv2.findNonZero(digit_mask)

    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)

    # Crop digit with padding
    padding = int(max(w, h) * 0.15)

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(width, x + w + padding)
    y2 = min(height, y + h + padding)

    cropped = digit_mask[y1:y2, x1:x2]

    # Resize while maintaining aspect ratio
    crop_h, crop_w = cropped.shape
    scale = 20.0 / max(crop_h, crop_w)

    new_w = max(1, int(crop_w * scale))
    new_h = max(1, int(crop_h * scale))

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    # Put digit in 28x28 black canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)

    start_x = (28 - new_w) // 2
    start_y = (28 - new_h) // 2

    canvas[start_y:start_y + new_h,
           start_x:start_x + new_w] = resized

    # Center using center of mass
    moments = cv2.moments(canvas)

    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]

        matrix = np.float32([
            [1, 0, round(13.5 - cx)],
            [0, 1, round(13.5 - cy)]
        ])

        canvas = cv2.warpAffine(canvas, matrix, (28, 28))

    return canvas



# Upload image
uploaded_file = st.file_uploader(
    "Upload a handwritten digit",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image")
    st.image(original_image, width=250)

    if st.button("Predict Digit"):

        processed = preprocess_image(original_image)

        if processed is None or np.max(processed) == 0:
            st.error("No clear handwritten digit detected.")
        else:

            # Prepare image for CNN
            input_image = processed.astype("float32") / 255.0
            input_image = input_image.reshape(1, 28, 28, 1)

            # Predict digit
            prediction = model.predict(input_image, verbose=0)

            predicted_digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction)) * 100

            st.subheader("Processed Image")
            st.image(processed, width=200, clamp=True)

            st.success(f"Predicted Digit: {predicted_digit}")

            st.write(
                f"Prediction Confidence: {confidence:.2f}%"
            )

            if confidence < 60:
                st.warning(
                    "Low confidence. The prediction may be incorrect."
                )
