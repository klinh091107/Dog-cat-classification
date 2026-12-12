# Cat and Dog Classification

Classify RGB images as cats or dogs using MLP, VGG16, and ResNet18. The project was extracted from the Kaggle notebook `linhnk911/dog-cat-classification`, version 18. VGG16 and ResNet18 use frozen pretrained backbones with trainable classification heads.

The organization follows [Sino-Nom Recognition](https://github.com/huynq2k4/Sino-Nom-recognition): `main.py` runs training, `data_util.py` handles images and datasets, and `model/` contains model architectures.

## Contributors

- Kaggle notebook author: `linhnk911`.

## Installation

1. Open a terminal in the project directory using Python 3.11 or 3.12.
2. Install dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Prepare the training dataset:

   ```text
   dataset/
   ├── cat_dog.csv
   └── cat_dog/
       ├── image_1.jpg
       └── ...
   ```

   The CSV must contain `image` (image filename) and `labels` (`0` for cat, `1` for dog), with no missing values.

4. Run training through `main.py`:

   ```bash
   python main.py --model all --data-dir /path/to/dataset
   ```

   Use `--model mlp`, `--model vgg`, or `--model resnet` to train one model. The previous `python train.py` command is replaced by `python main.py`; `train.py` now contains reusable training functions.

5. Launch the demo after training or copying existing model files into `models/`:

   ```bash
   python run_gradio.py
   ```

   The demo requires `mlp.keras`, `vgg16.keras`, and `resnet18.keras`. It does not require the training dataset. Add `--share` to create a temporary public Gradio link, or `--port 7861` to change the port.

### Training options

```bash
python main.py --model mlp --data-dir /path/to/dataset --epochs 20 --batch-size 32
python main.py --model all --data-dir /path/to/dataset --evaluate-test
python main.py --help
python run_gradio.py --help
```

- Random seed: `845`; stratified train/validation/test split: `70% / 10% / 20%`.
- Batch size: `32`; maximum epochs: `20`.
- Early stopping: validation loss, patience `3`, restoring the best weights.
- Learning rates: MLP `0.0001`, VGG16 `0.001`, ResNet18 `0.0001`.
- `--models-dir` changes the artifact directory for training or the demo.
- `--evaluate-test` evaluates the held-out test split; use it after finalizing the configuration.
- `--overwrite` replaces existing model files by training fresh models; it does not resume training.

### Image preprocessing

- MLP: resize RGB images to `64 x 64` and divide pixel values by `255`.
- VGG16: resize to `224 x 224` and apply VGG16 `preprocess_input`.
- ResNet18: use `ResNetImageConverter` from `hf://keras/resnet_18_imagenet`.

Training and inference share these functions in `data_util.py`. Training saves `resnet_preprocessing.json`; copy it with the model files for offline inference. If it is missing, the demo retrieves the converter configuration from the preset. Initial training of the pretrained backbones also requires access to their weights.

Use matching TensorFlow, Keras, and KerasHub versions when loading models exported from Kaggle. The dependency ranges in `requirements.txt` are not a fully verified lockfile. Dependencies must be installed even to import the modules or display CLI help, because imports are at module level.

### Kaggle

Place the project in `/kaggle/working/cat_dog_project`, install its dependencies, and run:

```python
%run /kaggle/working/cat_dog_project/main.py --model all --models-dir /kaggle/working/models
```

The default dataset path is `/kaggle/input/datasets/ashfakyeafi/cat-dog-images-for-classification`; override it with `--data-dir` if needed. Run the demo in an interactive session:

```python
%run /kaggle/working/cat_dog_project/run_gradio.py --models-dir /kaggle/working/models --share
```

Download the saved artifacts before the Kaggle session ends. Avoid rerunning the original notebook training cells when using this entry point.

## Structure

```text
.
├── main.py             # Parse arguments, validate data, split data, and run training
├── config.py           # Backend configuration, paths, filenames, and learning rates
├── data_util.py        # Shared image preprocessing and dataset construction
├── train.py            # Build, compile, train, evaluate, and save models
├── run_gradio.py       # Load trained models and launch the English demo
├── model/
│   ├── MLP.py          # MLP architecture
│   ├── VGG16.py        # Frozen VGG16 backbone and classification head
│   └── ResNet18.py     # Frozen ResNet18 backbone and classification head
├── models/
│   └── README.txt      # Instructions for saved model artifacts
├── requirements.txt
└── README.md
```

All imports are at the top of each Python module. Entry points use a `__main__` guard, so importing them does not start training or launch the demo. `config.py` selects the TensorFlow backend before modules import Keras libraries.

## Result

No trained weights or measured results are included in this directory. The demo displays predicted class probabilities, not measured test accuracy.

Training writes `<model>_results.json` with validation metrics, optional test metrics, training history, settings, and package versions. The positive class is dog (`1`); the negative class is cat (`0`).

## Reports

Generated reports and model files are saved in `models/` by default. No separate project report is included.
