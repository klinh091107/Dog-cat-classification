import json
from pathlib import Path

from config import RESNET_PRESET

import keras_hub
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.vgg16 import preprocess_input


def get_resnet_converter(model_dir):
    """Load the saved converter configuration, or fetch the preset if missing."""
    config_path = Path(model_dir) / "resnet_preprocessing.json"
    if config_path.exists():
        return tf.keras.layers.deserialize(json.loads(config_path.read_text()))
    return keras_hub.layers.ResNetImageConverter.from_preset(
        RESNET_PRESET, image_size=(224, 224)
    )


def preprocess_image(image, model_name, resnet_converter=None):
    """Preprocess RGB pixels in the range 0-255 for training and inference."""
    image = tf.cast(image, tf.float32)
    if model_name == "mlp":
        return tf.image.resize(image, (64, 64)) / 255.0
    if model_name == "vgg":
        return preprocess_input(tf.image.resize(image, (224, 224)))
    if model_name == "resnet" and resnet_converter is not None:
        return resnet_converter(image)
    raise ValueError("Unknown model name or missing ResNet converter.")


def make_dataset(filenames, labels, image_dir, model_name, converter,
                 batch_size=32, training=False):
    paths = [str(image_dir / filename) for filename in filenames]
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, np.asarray(labels, dtype=np.float32))
    )
    if training:
        dataset = dataset.shuffle(len(paths), seed=845, reshuffle_each_iteration=True)

    def load_example(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3,
                                   expand_animations=False)
        image.set_shape((None, None, 3))
        image = preprocess_image(image, model_name, converter)
        return image, tf.reshape(label, (1,))

    return (dataset.map(load_example, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size).prefetch(tf.data.AUTOTUNE))
