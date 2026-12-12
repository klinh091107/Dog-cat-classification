import os
from pathlib import Path

# Select the backend before importing TensorFlow, Keras, or KerasHub.
os.environ["KERAS_BACKEND"] = "tensorflow"

ROOT = Path(__file__).resolve().parent
MODEL_FILES = {"mlp": "mlp.keras", "vgg": "vgg16.keras", "resnet": "resnet18.keras"}
RESNET_PRESET = "hf://keras/resnet_18_imagenet"
LEARNING_RATES = {"mlp": 0.0001, "vgg": 0.001, "resnet": 0.0001}
