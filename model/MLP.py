import config  # Configure the Keras backend before library imports.

from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import Flatten, Dense, Dropout


def build_mlp():
    """Build the MLP classifier for RGB images scaled to [0, 1] at 64x64."""
    model = Sequential([
        Input(shape=(64, 64, 3)),
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(1, activation="sigmoid")
    ], name="mlp_cat_dog")
    return model
