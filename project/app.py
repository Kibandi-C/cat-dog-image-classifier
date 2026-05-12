import os
import io
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image as keras_image
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ── Config ────────────────────────────────────────────────────
MODEL_PATH   = "cat_dog_model.keras"
IMG_SIZE     = (160, 160)
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

# ── Load model once at startup ────────────────────────────────
print("Loading model...")
model = keras.models.load_model(MODEL_PATH)
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
print("Model ready.")


def allowed_file(filename):
    return os.path.splitext(filename.lower())[1] in ALLOWED_EXTS


def predict_image(file_bytes):
    img      = keras_image.load_img(io.BytesIO(file_bytes), target_size=IMG_SIZE)
    img_arr  = keras_image.img_to_array(img)
    img_arr  = preprocess_input(img_arr)
    img_arr  = np.expand_dims(img_arr, axis=0)
    score    = model.predict(img_arr, verbose=0)[0][0]
    label      = "Dog" if score >= 0.5 else "Cat"
    confidence = float(score) if score >= 0.5 else float(1 - score)
    return label, confidence


# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if not file or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Use JPG, PNG, or WEBP."}), 400

    file_bytes = file.read()
    label, confidence = predict_image(file_bytes)

    return jsonify({
        "label":      label,
        "confidence": round(confidence * 100, 1),
        "emoji":      "🐱" if label == "Cat" else "🐶",
    })


if __name__ == "__main__":
    app.run(debug=True)