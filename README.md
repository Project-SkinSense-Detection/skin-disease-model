# Skin Disease Model

## Description

The Skin Disease Model project implements a custom TensorFlow image classifier to detect and classify common skin diseases. The model and training pipeline are implemented and demonstrated in `skin-disease-capstone.ipynb`.

## Project structure

- `pyproject.toml` — project metadata and dependencies
- `README.md` — repository overview
- `skin-disease-capstone.ipynb` — interactive notebook containing data loading, model definition, training loop, TensorBoard logging, and evaluation
- `assets/` — exported image snapshots from TensorBoard (training/validation curves, confusion matrix snapshots)
- `logs/gradient` — TensorBoard event logs (open with `tensorboard --logdir logs/gradient`)

## Model architecture (from `skin-disease-capstone.ipynb`)

- Base model: `EfficientNetB0` (pre-trained on ImageNet) used as a feature extractor with `include_top=False` and `input_shape=(224, 224, 3)`.
- Wrapper: `CustomEfficientNet` class that composes the base EfficientNet with a lightweight custom classification head.
- Classification head:
  - `GlobalAveragePooling2D` pooling layer.
  - `Dropout(0.2)` top dropout.
  - Final `CustomDense(num_classes=15)` producing logits (softmax applied at inference).
- Other components defined in the notebook:
  - `CustomDense` — small dense-layer wrapper used for the final prediction layer.
  - `CustomCategoricalEntropy` — loss wrapper that one-hot encodes targets and clips predictions.

Notes: the `CustomEfficientNet` model is registered with Keras serialization decorators in the notebook and returns raw logits from the final `CustomDense` layer.


## Training configuration (as used in the notebook)

- Dataset: loaded via `image_dataset_from_directory` with `image_size=(224, 224)`, `crop_to_aspect_ratio=True`, and `seed=42`.
- Batch size: `BATCH_SIZE = 32`.
- Image size: `SIZE = 224`.
- Loss: `CustomCategoricalEntropy(num_classes=15)` — one-hot wrapper around categorical cross-entropy with clipping.
- Metrics: `SparseCategoricalAccuracy` (logged as `train_accuracy` / `val_accuracy`).
- Optimizers / training phases:
  - Phase 1 (WarmUp): base EfficientNet frozen, `optimizer = Adam(learning_rate=1e-3)`, trained for `epochs=5`.
  - Phase 2 (Fine-tune): base EfficientNet unfrozen, `fine_tune_optimizer = Adam(learning_rate=1e-5)`, trained for `epochs=15`.
- Callbacks:
  - `CustomEarlyStop(target_accuracy=0.95)` — stops training if accuracy reaches 95%.
  - `AdaptiveLearningRate(factor=0.5, patience=3, min_lr=1e-6, max_lr=1e-2)` — reduces LR when validation loss plateaus.
  - `ModelCheckpoint(filepath='best_model_eff.keras', monitor='val_loss', mode='min', save_best_only=True, verbose=1)` — saves the best model by validation loss.
- Training loop: the notebook uses a custom `model_training(model, train_ds, val_ds, optimizer, epochs=...)` function that runs a manual training/validation loop and writes TensorBoard summaries to `logs/gradient/<timestamp>/{train,val}`.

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

## Test Report
![Test Report](assets/classification_report.png)
![Test Confusion_matrix](assets/confusion_matrix.png)

## Best Model
![best_model](https://drive.google.com/file/d/1Yiw_CFF9WjDFPOs1LtS4r5kQ9U9e_Ia5/view?usp=drive_link)

## How to inspect logs locally

Run TensorBoard from the repository root and point it at `logs/`:

```bash
tensorboard --logdir logs/gradient --port 6006
```

Open `http://localhost:6006` and inspect `Scalars` (loss/accuracy) and `Images` (if logged). The `assets/` folder contains exported PNGs for quick reference.
