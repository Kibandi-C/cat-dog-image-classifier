import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image as keras_image

MODEL_PATH  = "cat_dog_model.keras"
PERSONAL_DIR = "my_cats"
IMG_SIZE    = (160, 160)

model = keras.models.load_model(MODEL_PATH)
preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

image_files = [
    f for f in os.listdir(PERSONAL_DIR)
    if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
]

print(f"\nRunning predictions on {len(image_files)} photo(s):\n")

for fname in image_files:
    img_path = os.path.join(PERSONAL_DIR, fname)
    img      = keras_image.load_img(img_path, target_size=IMG_SIZE)
    img_arr  = keras_image.img_to_array(img)
    img_arr  = preprocess_input(img_arr)
    img_arr  = np.expand_dims(img_arr, axis=0)

    score = model.predict(img_arr, verbose=0)[0][0]
    label = "🐶 Dog" if score >= 0.5 else "🐱 Cat"
    confidence = score if score >= 0.5 else 1 - score

    print(f"  {fname:<30} → {label}  (confidence: {confidence:.1%})")