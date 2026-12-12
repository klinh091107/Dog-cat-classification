from config import RESNET_PRESET

import keras_hub
from tensorflow.keras import Sequential, Input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense


def build_resnet18():
    """Build a frozen ResNet18 backbone with a trainable binary classification head."""
    resnet_base = keras_hub.models.ResNetBackbone.from_preset(RESNET_PRESET)
    resnet_base.trainable = False

    model = Sequential([
        Input(shape=(224, 224, 3)),
        resnet_base,
        GlobalAveragePooling2D(),
        Dense(1, activation="sigmoid")
    ], name="resnet18_cat_dog")
    return model
