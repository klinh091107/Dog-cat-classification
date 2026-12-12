import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_FILES = {"mlp": "mlp.keras", "vgg": "vgg16.keras", "resnet": "resnet18.keras"}
PRESET = "hf://keras/resnet_18_imagenet"
LEARNING_RATES = {"mlp": 0.0001, "vgg": 0.001, "resnet": 0.0001}


def get_resnet_converter(model_dir):
    """Dùng cấu hình đã lưu; model cũ chưa có config thì tải lần đầu."""
    import tensorflow as tf
    import keras_hub
    config_path = Path(model_dir) / "resnet_preprocessing.json"
    if config_path.exists():
        return tf.keras.layers.deserialize(json.loads(config_path.read_text()))
    return keras_hub.layers.ResNetImageConverter.from_preset(
        PRESET, image_size=(224, 224)
    )


def preprocess_image(image, model_name, resnet_converter=None):
    import tensorflow as tf
    from tensorflow.keras.applications.vgg16 import preprocess_input
    image = tf.cast(image, tf.float32)
    if model_name == "mlp":
        return tf.image.resize(image, (64, 64)) / 255.0
    if model_name == "vgg":
        return preprocess_input(tf.image.resize(image, (224, 224)))
    if model_name == "resnet" and resnet_converter is not None:
        return resnet_converter(image)
    raise ValueError("Tên model sai hoặc thiếu resnet_converter.")


def make_dataset(filenames, labels, image_dir, model_name, converter,
                 batch_size=32, training=False):
    import numpy as np
    import tensorflow as tf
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


def build_model(name):
    if name == "mlp":
        from model.MLP import build_mlp
        return build_mlp()

    if name == "vgg":
        from model.VGG16 import build_vgg16
        return build_vgg16()

    if name == "resnet":
        from model.ResNet18 import build_resnet18
        return build_resnet18()

    raise ValueError(f"Không tìm thấy model: {name}")


def train_one(name, splits, args):
    import tensorflow as tf
    import importlib.metadata
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(845)
    converter = get_resnet_converter(args.models_dir) if name == "resnet" else None
    X_train, X_valid, X_test, y_train, y_valid, y_test = splits
    image_dir = args.data_dir / "cat_dog"
    train_ds = make_dataset(X_train, y_train, image_dir, name, converter,
                            args.batch_size, training=True)
    valid_ds = make_dataset(X_valid, y_valid, image_dir, name, converter, args.batch_size)
    model = build_model(name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATES[name]),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")]
    )
    model.summary()
    history = model.fit(
        train_ds, validation_data=valid_ds, epochs=args.epochs,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)],
        verbose=2
    )
    # Lưu model ngay khi train xong để không mất trọng số nếu bước sau gặp lỗi.
    destination = args.models_dir / MODEL_FILES[name]
    model.save(destination)
    if converter is not None:
        config = tf.keras.layers.serialize(converter)
        (args.models_dir / "resnet_preprocessing.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
    results = {"validation": model.evaluate(valid_ds, return_dict=True, verbose=0)}
    if args.evaluate_test:
        test_ds = make_dataset(X_test, y_test, image_dir, name, converter, args.batch_size)
        results["test"] = model.evaluate(test_ds, return_dict=True, verbose=0)
    report = {
        "model": name, "labels": {"0": "cat", "1": "dog"},
        "seed": 845, "split": [0.7, 0.1, 0.2],
        "batch_size": args.batch_size, "max_epochs": args.epochs,
        "learning_rate": LEARNING_RATES[name], "results": results,
        "history": history.history,
        "versions": {p: importlib.metadata.version(p)
                     for p in ["tensorflow", "keras", "keras-hub", "numpy"]}
    }
    (args.models_dir / f"{name}_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"\nĐã lưu: {destination}")
    print(json.dumps(results, indent=2))


