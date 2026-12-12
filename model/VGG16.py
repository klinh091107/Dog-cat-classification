import config  # Configure the Keras backend before library imports.

from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications.vgg16 import VGG16


def build_vgg16():
    """Build a frozen VGG16 backbone with a trainable binary classification head."""
    vgg_base = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    vgg_base.trainable = False

    model = Sequential([
        Input(shape=(224, 224, 3)),
        vgg_base,
        GlobalAveragePooling2D(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ], name="vgg16_cat_dog")
    return model
