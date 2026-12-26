"""Train, evaluate, and save the Dynamic ISL 1D-CNN + GRU word classifier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dataset import augment_dynamic_dataset, load_dynamic_dataset
from src.models import (
    benchmark_latency_ms,
    build_dynamic_model,
    export_tflite,
    save_label_map,
    save_training_artifacts,
)


def train_dynamic(
    data_dir: Path = config.DYNAMIC_DATA_DIR,
    epochs: int = config.DYNAMIC_EPOCHS,
    batch_size: int = config.DYNAMIC_BATCH_SIZE,
    aug_copies: int = 3,
    export_to_tflite: bool = False,
) -> dict:
    import tensorflow as tf

    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)

    X, y, labels = load_dynamic_dataset(data_dir, seq_len=config.SEQ_LEN)
    print(f"Loaded {len(X)} dynamic clips across {len(labels)} words: {labels}")

    stratify_all = y if np.min(np.bincount(y)) >= 3 else None
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=stratify_all,
    )
    val_ratio = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    stratify_tv = y_train_val if np.min(np.bincount(y_train_val)) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_ratio,
        random_state=config.RANDOM_SEED,
        stratify=stratify_tv,
    )

    X_train_aug, y_train_aug = augment_dynamic_dataset(
        X_train, y_train, copies_per_sample=aug_copies, seed=config.RANDOM_SEED
    )
    print(
        f"Split: train={len(X_train)} (augmented->{len(X_train_aug)}), "
        f"val={len(X_val)}, test={len(X_test)}"
    )

    model = build_dynamic_model(
        num_classes=len(labels),
        seq_len=X.shape[1],
        feature_dim=X.shape[2],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=12, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5
        ),
    ]

    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    latency_ms = benchmark_latency_ms(model, X_test[:1])

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(config.DYNAMIC_MODEL_PATH)
    save_label_map(labels, config.DYNAMIC_LABELS_PATH)

    summary = save_training_artifacts(
        history=history,
        y_true=y_test,
        y_pred=y_pred,
        labels=labels,
        prefix="dynamic",
        latency_ms=latency_ms,
    )
    print(
        f"\nSaved dynamic model -> {config.DYNAMIC_MODEL_PATH}\n"
        f"Test Accuracy: {summary['test_accuracy'] * 100:.2f}% | "
        f"Mean Inference: {summary['mean_inference_ms']:.2f} ms"
    )

    if export_to_tflite:
        tflite_path = export_tflite(model, config.MODELS_DIR / "dynamic_model.tflite")
        print(f"Exported TFLite model -> {tflite_path}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Dynamic ISL 1D-CNN+GRU Classifier")
    parser.add_argument("--data-dir", type=str, default=str(config.DYNAMIC_DATA_DIR))
    parser.add_argument("--epochs", type=int, default=config.DYNAMIC_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.DYNAMIC_BATCH_SIZE)
    parser.add_argument("--aug-copies", type=int, default=3)
    parser.add_argument("--tflite", action="store_true")
    args = parser.parse_args()

    train_dynamic(
        data_dir=Path(args.data_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        aug_copies=args.aug_copies,
        export_to_tflite=args.tflite,
    )


if __name__ == "__main__":
    main()
