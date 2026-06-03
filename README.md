# Skin Disease Model

## Description

The Skin Disease Model project implements a custom TensorFlow image classifier to detect and classify common skin diseases. The model and training pipeline are implemented and demonstrated in `skin-disease-capstone.ipynb`.

## Project structure

- `pyproject.toml` — project metadata and dependencies
- `README.md` — repository overview
- `skin-disease-capstone.ipynb` — interactive notebook containing data loading, model definition, training loop, TensorBoard logging, and evaluation
- `assets/` — exported image snapshots from TensorBoard (training/validation curves, confusion matrix snapshots)
- `logs/radient` — TensorBoard event logs (open with `tensorboard --logdir logs/gradient`)

## Model architecture (from `skin-disease-capstone.ipynb`)

- Input preprocessing: `Rescaling(1./255)` applied to raw RGB images (target size 224×224).
- Custom building blocks:
  - `CustomConv`: lightweight Conv2D + BatchNormalization + ReLU.
  - `CustomDense`: small custom dense layer wrapper exposing `units` and `activation`.
- Convolutional stack:
  1. `CustomConv(filters=32)` → MaxPool
  2. `CustomConv(filters=64)` → MaxPool
  3. `CustomConv(filters=128)` → MaxPool
  4. `CustomConv(filters=256)` → MaxPool
  5. `CustomConv(filters=512)`
- Sequence & attention:
  - Feature map is reshaped to sequence form `[batch, h*w, c]` and passed through a `MultiHeadAttention(num_heads=4, key_dim=128)` layer.
  - Global pooling: `GlobalAveragePooling1D` over attention outputs.
- Dense head:
  - `CustomDense(256)` → `Dropout(0.2)`
  - `CustomDense(128)` → `Dropout(0.2)`
  - `CustomDense(64)` → `CustomDense(32)`
  - Final classifier: `CustomDense(num_classes=15)` producing logits (softmax applied at prediction time).

Notes: the model is registered as `ImageClassifierModel` in the notebook and uses a custom categorical cross-entropy loss (`CustomCategoricalEntropy`) and several callbacks (`CustomEarlyStop`, `AdaptiveLearningRate`, `ModelCheckpoint`).

## Training configuration (as used in the notebook)

- Dataset: loaded via `image_dataset_from_directory` with `image_size=(224, 224)` and `crop_to_aspect_ratio=True`.
- Batch size: 32
- Image size: 224 × 224
- Optimizer: `Adam` with initial learning rate `1e-3` (set when `model.compile` is called).
- Loss: `CustomCategoricalEntropy` (wrapper around categorical cross-entropy with clamping)
- Metrics: `SparseCategoricalAccuracy` for train/val/test
- Callbacks:
  - `CustomEarlyStop(target_accuracy=0.95)` — stops if train accuracy reaches 95%
  - `AdaptiveLearningRate(factor=0.5, patience=3, min_lr=1e-6, max_lr=1e-2)` — reduces LR on plateau
  - `ModelCheckpoint(filepath="best_model.keras", monitor="val_accuracy", save_best_only=True)`
- Training loop: custom training loop implemented in `model_training(...)` and invoked with `epochs=30` in the notebook (training writes scalars to `logs/gradient/<timestamp>/train` and `.../val`).

## Results (training / validation / test)

The notebook writes scalar summaries to TensorBoard and also evaluates the final model on the test set with `evaluate_model(test_set)`. The numeric final values will appear in the notebook output when run and can be read from the TensorBoard scalars under the corresponding run folder in `logs/gradient/`.

Below are the exported image snapshots from `assets/` capturing the key training curves from the run:

### Training loss

![Training loss](assets/train_loss.png)

### Training accuracy

![Training accuracy](assets/train_acc.png)

### Validation loss

![Validation loss](assets/val_loss.png)

### Validation accuracy

![Validation accuracy](assets/val_acc.png)

## How to inspect logs locally

Run TensorBoard from the repository root and point it at `logs/`:

```bash
tensorboard --logdir logs/gradient --port 6006
```

Open `http://localhost:6006` and inspect `Scalars` (loss/accuracy) and `Images` (if logged). The `assets/` folder contains exported PNGs for quick reference.
