import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


ARCHITECTURES = ("feedforward", "lstm", "gru", "tcn", "cnn_lstm")


def build_model(architecture, x_train, *, task="classification", learning_rate=0.001):
    """Build a model for windows shaped (examples, sessions, features)."""
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Choose an architecture from {ARCHITECTURES}.")
    if task not in ("classification", "regression"):
        raise ValueError("Task must be 'classification' or 'regression'.")

    x_train = np.asarray(x_train, dtype="float32")
    if x_train.ndim != 3 or not all(x_train.shape):
        raise ValueError("x_train must have shape (examples, sessions, features).")
    if not np.isfinite(x_train).all():
        raise ValueError("Training windows must contain only finite values.")

    sessions, feature_count = x_train.shape[1:]
    inputs = keras.Input(shape=(sessions, feature_count))

    # Learn one mean and variance per feature from training windows only.
    normalize = layers.Normalization(axis=-1)
    normalize.adapt(x_train)
    x = normalize(inputs)

    if architecture == "feedforward":
        x = layers.Flatten()(x)
        x = layers.Dense(8, activation="relu")(x)

    elif architecture == "lstm":
        x = layers.LSTM(8)(x)

    elif architecture == "gru":
        x = layers.GRU(8)(x)

    elif architecture == "tcn":
        x = layers.Conv1D(8, kernel_size=1)(x)
        for dilation in (1, 2, 4, 8):
            residual = layers.Conv1D(
                8, kernel_size=3, dilation_rate=dilation, padding="causal"
            )(x)
            x = layers.Activation("relu")(layers.Add()([x, residual]))
        # Read the TCN representation at the latest session.
        x = layers.Cropping1D(cropping=(sessions - 1, 0))(x)
        x = layers.Flatten()(x)

    elif architecture == "cnn_lstm":
        x = layers.Conv1D(8, kernel_size=3, padding="causal", activation="relu")(x)
        x = layers.LSTM(8)(x)

    if task == "classification":
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        # The regression target is future realized volatility.
        outputs = layers.Dense(1, activation="softplus")(x)
        loss = "mean_squared_error"

    model = keras.Model(inputs, outputs, name=f"{architecture}_{task}")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
    )
    return model
