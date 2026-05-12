# Cat or Dog? — CNN Image Classifier

A binary image classifier built with **Transfer Learning on MobileNetV2** that determines whether a photo contains a cat or a dog. Includes a training pipeline and a Flask web app with a drag-and-drop interface.



---

## How it works

The model uses **MobileNetV2** pre-trained on ImageNet as a feature extractor. A custom classification head (GlobalAveragePooling → Dense(128) → Sigmoid) is trained on top of it in two phases:

1. **Phase 1 — Head training:** the MobileNetV2 base is frozen; only the new head layers are trained.
2. **Phase 2 — Fine-tuning:** the upper layers of the base are unfrozen and retrained at a much lower learning rate.

The web app loads the saved `.keras` model and serves predictions via a REST endpoint consumed by a single-page frontend.

---

## Project structure

```
project/
├── cat_dog_classifier.py   # Training pipeline (phases 1 & 2 + plotting)
├── app.py                  # Flask web app
├── predict.py              # CLI batch-prediction on a local image folder
├── sort_dataset.py         # One-time script to organise the Kaggle dataset
├── templates/
│   └── index.html          # Frontend (drag-and-drop upload UI)
├── data/                   # Training data — not included, see setup below
│   ├── train/
│   │   ├── cats/
│   │   └── dogs/
│   └── validation/
│       ├── cats/
│       └── dogs/
└── cat_dog_model.keras     # Trained model — not included, train locally
```

---

## Setup

### 1. Prerequisites

- Python 3.9 or later
- pip

### 2. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd SIT211_NeuralNet

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install tensorflow flask numpy matplotlib werkzeug
```

> If you have a CUDA-capable GPU, install `tensorflow[and-cuda]` instead of `tensorflow` for faster training.

### 4. Get the dataset

Download the **Dogs vs. Cats** dataset from Kaggle:  
[https://www.kaggle.com/c/dogs-vs-cats/data](https://www.kaggle.com/c/dogs-vs-cats/data)

Extract the archive so you have a flat folder of `cat.*.jpg` and `dog.*.jpg` files, then open `sort_dataset.py` and update the `SOURCE_DIR` path to point at that folder:

```python
SOURCE_DIR = r"C:\path\to\your\extracted\train"
```

Run the script from the repo root to populate `project/data/`:

```bash
python project/sort_dataset.py
```

This copies 800 training images and 200 validation images per class into the expected directory structure.

### 5. Train the model

```bash
cd project
python cat_dog_classifier.py
```

Training runs two phases automatically. When finished it saves the best weights to `cat_dog_model.keras` and writes a `training_curves.png` plot.

Key hyperparameters are at the top of `cat_dog_classifier.py` and can be adjusted without hunting through the code:

| Variable | Default | Description |
|---|---|---|
| `EPOCHS` | 10 | Initial training epochs |
| `BATCH_SIZE` | 16 | Lower = less RAM required |
| `FINE_TUNE_AT` | 100 | MobileNetV2 layer index to unfreeze from |
| `LEARNING_RATE` | 1e-4 | Initial learning rate |

---

## Running the web app

```bash
cd project
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser. Drag and drop (or browse for) any JPG, PNG, or WEBP image and click **Analyse Image** to get a prediction with a confidence score.

---

## CLI batch prediction

To run predictions on a folder of your own images, place them in `project/my_cats/` (or change `PERSONAL_DIR` in `predict.py`) and run:

```bash
cd project
python predict.py
```

Output example:

```
Running predictions on 3 photo(s):

  IMG_0837.jpg                   → Cat  (confidence: 94.2%)
  IMG_0838.jpg                   → Cat  (confidence: 88.7%)
  IMG_0839.jpg                   → Dog  (confidence: 61.3%)
```

---

## Stack

| Component | Library |
|---|---|
| Model | TensorFlow / Keras |
| Base model | MobileNetV2 (ImageNet weights) |
| Web framework | Flask |
| Frontend | Vanilla HTML / CSS / JS |
| Data | Kaggle Dogs vs. Cats |
