
import json
import numpy as np
import tensorflow as tf

from pathlib import Path
from model_utils import build_feature_extractor
from video_utils import sample_frames

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "cnn_lstm_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
def predict_video(video_path):
    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        raise FileNotFoundError("Train the model first using python train.py")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_PATH, "r") as file:
        classes = json.load(file)

    extractor = build_feature_extractor()

    frames = sample_frames(video_path)

    processed = tf.keras.applications.mobilenet_v2.preprocess_input(frames)

    features = extractor.predict(
        processed,
        verbose=0,
        batch_size=4
    )

    features = np.expand_dims(features, axis=0)

    predictions = model.predict(features, verbose=0)[0]

    index = int(np.argmax(predictions))

    return {
        "activity": classes[index],
        "confidence": float(predictions[index]) * 100,
        "all_scores": {
            classes[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(classes))
        }
    }
