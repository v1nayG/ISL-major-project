"""Deep learning models (Static MLP & Dynamic 1D-CNN+GRU) and evaluation utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Nirmala UI", "Mangal", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

import config


def _import_tf():
    import tensorflow as tf

    return tf


def build_static_mlp(
    num_classes: int,
    input_dim: int = config.FEATURE_DIM,
    learning_rate: float = config.LEARNING_RATE,
):
    """Compact Keras MLP for static ISL alphabets (A-Z) and digits (1-9)."""
    tf = _import_tf()
    layers = tf.keras.layers

    model = tf.keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="landmark_input"),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.35),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.25),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.15),
            layers.Dense(num_classes, activation="softmax", name="probs"),
        ],
        name="isl_static_mlp",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_dynamic_model(
    num_classes: int,
    seq_len: int = config.SEQ_LEN,
    feature_dim: int = config.FEATURE_DIM,
    learning_rate: float = config.LEARNING_RATE,
):
    """Lightweight 1D-CNN + GRU for dynamic ISL word-level signs."""
    tf = _import_tf()
    layers = tf.keras.layers

    model = tf.keras.Sequential(
        [
            layers.Input(shape=(seq_len, feature_dim), name="sequence_input"),
            layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling1D(pool_size=2),
            layers.GRU(64, return_sequences=False, dropout=0.25),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.25),
            layers.Dense(num_classes, activation="softmax", name="probs"),
        ],
        name="isl_dynamic_cnn_gru",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_label_map(labels: List[str], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(labels), f, indent=2)


def load_label_map(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return list(json.load(f))


def load_trained_model(model_path: Path, labels_path: Path):
    """Load a saved Keras model along with its ordered label list."""
    tf = _import_tf()
    model_path = Path(model_path)
    labels_path = Path(labels_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label map not found: {labels_path}")
    model = tf.keras.models.load_model(model_path)
    labels = load_label_map(labels_path)
    return model, labels


def export_tflite(model, out_path: Path) -> Path:
    """Convert a Keras model to TFLite for lower CPU inference latency."""
    tf = _import_tf()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    try:
        tflite_bytes = converter.convert()
    except Exception:
        # Recurrent layers (GRU/LSTM) require Select TF ops when tensor list ops are not unrolled
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
        converter._experimental_lower_tensor_list_ops = False
        tflite_bytes = converter.convert()
    out_path.write_bytes(tflite_bytes)
    return out_path


def benchmark_latency_ms(model, sample_input: np.ndarray, runs: int = 200) -> float:
    """Measure mean single-sample inference latency in milliseconds."""
    # Warm-up
    for _ in range(10):
        _ = model(sample_input, training=False)
    t0 = time.perf_counter()
    for _ in range(runs):
        _ = model(sample_input, training=False)
    elapsed = time.perf_counter() - t0
    return (elapsed / runs) * 1000.0


def save_training_artifacts(
    history,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    prefix: str,
    results_dir: Path = config.RESULTS_DIR,
    latency_ms: float | None = None,
) -> Dict[str, object]:
    """Save accuracy/loss curve, confusion matrix PNG, and JSON evaluation summary."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.history.get("accuracy", []), label="Train")
    axes[0].plot(history.history.get("val_accuracy", []), label="Val")
    axes[0].set_title(f"{prefix} Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history.get("loss", []), label="Train")
    axes[1].plot(history.history.get("val_loss", []), label="Val")
    axes[1].set_title(f"{prefix} Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(results_dir / f"{prefix}_curves.png", dpi=140)
    plt.close(fig)

    # 2. Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    size = max(6, min(14, len(labels) * 0.45))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{prefix} Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(results_dir / f"{prefix}_confusion_matrix.png", dpi=140)
    plt.close(fig)

    # 3. Text & JSON classification report
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    accuracy = float(np.mean(y_true == y_pred)) if len(y_true) else 0.0
    summary = {
        "prefix": prefix,
        "test_accuracy": round(accuracy, 4),
        "num_classes": len(labels),
        "test_samples": int(len(y_true)),
        "mean_inference_ms": round(latency_ms, 3) if latency_ms is not None else None,
        "report": report_dict,
    }
    with open(results_dir / f"{prefix}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
