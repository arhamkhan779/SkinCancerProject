import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io
import os

# -------------------------
# Load Model
# -------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("compressed_model.h5")
    return model

model = load_model()
st.title("🩺 Skin Cancer Detection App")
st.markdown("Upload a pathology image to predict whether it shows **Cancer** or **Normal** tissue.")
st.write("---")

# -------------------------
# Saliency Map Function
# -------------------------
def get_saliency_map(model, img_array, class_index=None):
    """
    Generate saliency map for a single image.
    - model: trained CNN
    - img_array: input image of shape (1,224,224,3)
    - class_index: index of class to explain (default = predicted class)
    """
    img_array = tf.convert_to_tensor(img_array, dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_array)
        predictions = model(img_array)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, img_array)
    saliency = tf.reduce_max(tf.abs(grads), axis=-1)[0]
    saliency = (saliency - tf.reduce_min(saliency)) / (tf.reduce_max(saliency) - tf.reduce_min(saliency) + 1e-8)
    return saliency.numpy()

# -------------------------
# Image Upload
# -------------------------
uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    input_img = np.expand_dims(img_array, axis=0)

    # -------------------------
    # Prediction
    # -------------------------
    pred = model.predict(input_img)
    pred_label = "Cancer" if pred[0][0] > 0.5 else "Normal"

    st.subheader("🔍 Prediction Result")
    st.write(f"**Prediction:** {pred_label}")
   
    # -------------------------
    # Generate Saliency Map
    # -------------------------
    saliency = get_saliency_map(model, input_img)

    # Plot both images side by side
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(img_resized)
    axes[1].imshow(saliency, cmap='jet', alpha=0.5)
    axes[1].set_title("Saliency Map")
    axes[1].axis("off")

    st.pyplot(fig)

else:
    st.info("👆 Upload an image to get started.")

# -------------------------
# Footer
# -------------------------
st.write("---")
st.caption("Developed with ❤️ using TensorFlow & Streamlit.")
