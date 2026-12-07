
import tensorflow as tf

IMAGE_SIZE = 160
NUM_FRAMES = 20
FEATURE_SIZE = 1280

def build_feature_extractor():
    base = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )
    base.trainable = False
    return base

def extract_features(frames, extractor):
    frames = tf.convert_to_tensor(frames, dtype=tf.float32)
    frames = tf.keras.applications.mobilenet_v2.preprocess_input(frames)
    features = extractor.predict(frames, verbose=0)
    return features

def build_cnn_lstm(num_classes):
    inputs = tf.keras.Input(shape=(NUM_FRAMES, FEATURE_SIZE))
    x = tf.keras.layers.LSTM(64)(inputs)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax"
    )(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
