# ============================================================
#  Cat vs Dog Classifier — Transfer Learning with MobileNetV2
#  University Project Starter Script
#  Stack: Python · TensorFlow / Keras
# ============================================================

# ── 0. IMPORTS ───────────────────────────────────────────────
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image as keras_image
import matplotlib.pyplot as plt

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {tf.config.list_physical_devices('GPU')}")

# ── 1. CONFIGURATION ─────────────────────────────────────────
# Tweak these values as needed without hunting through the code.
IMG_SIZE    = (160, 160)       # MobileNetV2 works well at 160×160
BATCH_SIZE  = 16               # Low value = gentler on CPU/RAM
EPOCHS      = 10               # Start here; raise after first run
FINE_TUNE_AT = 100             # Unfreeze layers from this index onwards (fine-tune phase)
LEARNING_RATE = 1e-4

# ── Dataset directory structure expected ─────────────────────
# data/
#   train/
#     cats/   ← cat images
#     dogs/   ← dog images
#   validation/
#     cats/
#     dogs/
BASE_DATA_DIR  = "data"
TRAIN_DIR      = os.path.join(BASE_DATA_DIR, "train")
VAL_DIR        = os.path.join(BASE_DATA_DIR, "validation")
PERSONAL_DIR   = "my_cats"    # Folder for your personal cat photos

MODEL_SAVE_PATH = "cat_dog_model.keras"


# ── 2. DATA PIPELINE ─────────────────────────────────────────
# Data augmentation: artificially expand the training set by
# randomly flipping, rotating, and zooming images. This is
# critical for preventing overfitting on a ~1-2k image dataset.

def build_data_pipeline():
    """Creates training and validation tf.data datasets."""

    # Augmentation is applied ONLY on the training set.
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="augmentation")

    # Preprocessing function: scales pixels from [0,255] → [-1,1]
    # (MobileNetV2's expected input range)
    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

    # Load training set from directory
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",   # 0 = cats, 1 = dogs
        shuffle=True,
        seed=42,
    )

    # Load validation set from directory
    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False,
    )

    # Print detected class names to confirm folder mapping
    print(f"\nClass names (train): {train_ds.class_names}")

    # Apply augmentation + preprocessing, then prefetch for speed
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = (
        train_ds
        .map(lambda x, y: (data_augmentation(x, training=True), y),
             num_parallel_calls=AUTOTUNE)
        .map(lambda x, y: (preprocess_input(x), y),
             num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )

    val_ds = (
        val_ds
        .map(lambda x, y: (preprocess_input(x), y),
             num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )

    return train_ds, val_ds


# ── 3. MODEL ARCHITECTURE ────────────────────────────────────
def build_model():
    """
    Constructs the transfer learning model:
      Base  → MobileNetV2 (frozen, pre-trained on ImageNet)
      Head  → GlobalAveragePooling → Dense(128) → Sigmoid output
    """

    # Load MobileNetV2 without its original top (classification) layers.
    # include_top=False gives us the raw feature extractor.
    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    # FREEZE the base — we only want to train our custom head first.
    base_model.trainable = False
    print(f"\nBase model layers: {len(base_model.layers)}")
    print(f"Trainable variables (frozen phase): {len(base_model.trainable_variables)}")

    # Build the full model using Keras Functional API
    inputs  = keras.Input(shape=(*IMG_SIZE, 3))
    x       = base_model(inputs, training=False)  # training=False keeps BN layers frozen
    x       = layers.GlobalAveragePooling2D()(x)
    x       = layers.Dropout(0.2)(x)              # regularisation
    x       = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)  # binary output

    model = keras.Model(inputs, outputs, name="CatDogClassifier")
    return model, base_model


# ── 4. COMPILE & TRAIN ───────────────────────────────────────
def compile_and_train(model, train_ds, val_ds, epochs=EPOCHS):
    """Compiles and runs the initial training (frozen base) phase."""

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # Callbacks: save the best weights, stop early if no improvement
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH,
            save_best_only=True,
            monitor="val_accuracy",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print("\n🚀 Starting Phase 1: Training classification head (base frozen)...\n")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )
    return history


# ── 5. FINE-TUNING (OPTIONAL BUT RECOMMENDED) ────────────────
def fine_tune(model, base_model, train_ds, val_ds, fine_tune_epochs=5):
    """
    Phase 2: Unfreeze part of the base model and retrain at a
    very low learning rate. This squeezes extra accuracy out of
    the pre-trained features.
    """
    base_model.trainable = True

    # Only unfreeze layers from FINE_TUNE_AT index onwards
    for layer in base_model.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    trainable_count = sum(1 for l in base_model.layers if l.trainable)
    print(f"\nFine-tuning: {trainable_count} base layers unfrozen (from index {FINE_TUNE_AT})")

    # Much lower LR to avoid destroying the pre-learned weights
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    print("\n🔧 Starting Phase 2: Fine-tuning...\n")
    fine_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=fine_tune_epochs,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                MODEL_SAVE_PATH,
                save_best_only=True,
                monitor="val_accuracy",
                verbose=1,
            )
        ],
    )
    return fine_history


# ── 6. EVALUATION & PLOTTING ─────────────────────────────────
def plot_training(history, fine_history=None):
    """Plots accuracy and loss curves for quick visual feedback."""
    acc     = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss    = history.history["loss"]
    val_loss = history.history["val_loss"]

    if fine_history:
        acc      += fine_history.history["accuracy"]
        val_acc  += fine_history.history["val_accuracy"]
        loss     += fine_history.history["loss"]
        val_loss += fine_history.history["val_loss"]

    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc,     label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss,     label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.title("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    plt.show()
    print("Training curves saved → training_curves.png")


# ── 7. REAL-WORLD TEST (YOUR PERSONAL CAT PHOTOS) ────────────
def predict_personal_photos(model_path=MODEL_SAVE_PATH):
    """
    Loads the saved model and runs predictions on every image
    found inside the PERSONAL_DIR folder.
    Class mapping: score < 0.5 → Cat | score >= 0.5 → Dog
    """
    if not os.path.exists(model_path):
        print("No saved model found. Train the model first.")
        return

    model = keras.models.load_model(model_path)
    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

    image_files = [
        f for f in os.listdir(PERSONAL_DIR)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]

    if not image_files:
        print(f"No images found in '{PERSONAL_DIR}/'.")
        return

    print(f"\n🐱 Running predictions on {len(image_files)} personal photo(s):\n")

    for fname in image_files:
        img_path = os.path.join(PERSONAL_DIR, fname)
        img      = keras_image.load_img(img_path, target_size=IMG_SIZE)
        img_arr  = keras_image.img_to_array(img)
        img_arr  = preprocess_input(img_arr)
        img_arr  = np.expand_dims(img_arr, axis=0)  # add batch dimension

        score = model.predict(img_arr, verbose=0)[0][0]
        label = "🐶 Dog" if score >= 0.5 else "🐱 Cat"
        confidence = score if score >= 0.5 else 1 - score

        print(f"  {fname:<30} → {label}  (confidence: {confidence:.1%})")


# ── 8. ENTRY POINT ───────────────────────────────────────────
if __name__ == "__main__":
    # --- PHASE 1: Build & train with frozen base ---
    train_ds, val_ds = build_data_pipeline()
    model, base_model = build_model()
    history = compile_and_train(model, train_ds, val_ds, epochs=EPOCHS)

    # --- PHASE 2: Fine-tune (comment out if you want a quicker run) ---
    fine_history = fine_tune(model, base_model, train_ds, val_ds, fine_tune_epochs=5)

    # --- Plot curves ---
    plot_training(history, fine_history)

    # --- Test on your personal cat photos ---
    predict_personal_photos()