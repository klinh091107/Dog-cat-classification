import argparse
from pathlib import Path

from config import MODEL_FILES

import gradio as gr
import keras_hub  # Register ResNet layers when loading saved Keras models.
import numpy as np
import tensorflow as tf

from data_util import get_resnet_converter, preprocess_image

def main():
    parser = argparse.ArgumentParser(description="Run Gradio using three saved .keras models.")
    parser.add_argument("--models-dir", type=Path,
                        default=Path(__file__).resolve().parent / "models")
    parser.add_argument("--share", action="store_true", help="Create a temporary public demo link.")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    missing = [str(args.models_dir / f) for f in MODEL_FILES.values()
               if not (args.models_dir / f).is_file()]
    if missing:
        parser.error("Missing trained models:\n" + "\n".join(missing)
                     + "\nCopy trained models from Kaggle into this directory or run main.py first.")


    models = {name: tf.keras.models.load_model(args.models_dir / filename, compile=False)
              for name, filename in MODEL_FILES.items()}
    converter = get_resnet_converter(args.models_dir)

    def predict_image(image):
        if image is None:
            return None, None, None
        raw_image = np.asarray(image.convert("RGB"))
        results = []
        for name, model in models.items():
            processed = preprocess_image(raw_image, name, converter)
            batch = tf.expand_dims(processed, 0)
            probability = float(model(batch, training=False).numpy().reshape(-1)[0])
            results.append({"Cat": 1.0 - probability, "Dog": probability})
        return tuple(results)

    demo = gr.Interface(
        fn=predict_image,
        inputs=gr.Image(type="pil", label="Upload a cat or dog image"),
        outputs=[gr.Label(label=title, num_top_classes=2)
                 for title in ["MLP", "VGG16", "ResNet18"]],
        title="Cat and Dog Classification",
        description="Compare three trained models. Percentages represent predicted probabilities, not test accuracy."
    )
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
