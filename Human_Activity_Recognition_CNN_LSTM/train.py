
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

from model_utils import (
    build_feature_extractor,
    build_cnn_lstm
)
from video_utils import list_videos, sample_frames

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def main():
    videos = list_videos("dataset")

    if len(videos) < 3:
        print("Add more training videos.")
        return

    classes = sorted(set(label for _, label in videos))
    class_map = {name: i for i, name in enumerate(classes)}

    print("Classes:", classes)
    print("Loading CNN feature extractor...")

    extractor = build_feature_extractor()

    X = []
    y = []

    for path, label in videos:
        try:
            print("Processing:", path)

            frames = sample_frames(path)
            features = extractor.predict(
                tf.keras.applications.mobilenet_v2.preprocess_input(frames),
                verbose=0,
                batch_size=4
            )

            X.append(features)
            y.append(class_map[label])

        except Exception as error:
            print("Skipped:", path, error)

    if len(X) < 3 or len(set(y)) < 2:
        print("Not enough readable videos or classes.")
        return

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)

    print("Training LSTM...")

    model = build_cnn_lstm(len(classes))

    model.fit(
        X,
        y,
        epochs=25,
        batch_size=2,
        verbose=1
    )

    model.save(MODEL_DIR / "cnn_lstm_model.keras")

    with open(MODEL_DIR / "class_names.json", "w") as file:
        json.dump(classes, file, indent=2)

    print("\nTraining completed!")
    print("Model saved successfully.")

if __name__ == "__main__":
    main()
