"""Deep learning models (Static MLP & Dynamic 1D-CNN+GRU) and evaluation utilities."""

from __future__ import annotations

import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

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


def _load_keras3_archive_compat(model_path: Path, num_classes: int):
    """Load Keras 3 .keras Sequential archives on TensorFlow 2.15 (Keras 2) without losing weights."""
    import io
    import tempfile
    import h5py

    with zipfile.ZipFile(model_path, "r") as zf:
        cfg = json.loads(zf.read("config.json"))
        weights_bytes = zf.read("model.weights.h5")

    layers_cfg = cfg.get("config", {}).get("layers", [])
    if not layers_cfg:
        raise ValueError(f"Unsupported .keras archive layout in {model_path}")

    input_shape = layers_cfg[0]["config"].get("batch_shape") or layers_cfg[0]["config"].get("batch_input_shape")
    if input_shape and len(input_shape) == 3:
        model = build_dynamic_model(
            num_classes=num_classes, seq_len=int(input_shape[1]), feature_dim=int(input_shape[2])
        )
    elif input_shape and len(input_shape) == 2:
        model = build_static_mlp(num_classes=num_classes, input_dim=int(input_shape[1]))
    else:
        raise ValueError(f"Unsupported input shape {input_shape} in {model_path}")

    # Collect saved layer weights in sequential order from model.weights.h5
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
        tmp.write(weights_bytes)
        tmp_path = Path(tmp.name)
    try:
        saved_layers: Dict[str, List[np.ndarray]] = {}
        with h5py.File(tmp_path, "r") as hf:
            lg = hf["layers"]
            for lname in lg.keys():
                node = lg[lname]
                if "vars" in node and len(node["vars"].keys()) > 0:
                    keys = sorted(node["vars"].keys(), key=lambda k: int(k))
                    saved_layers[lname] = [node["vars"][k][:] for k in keys]
                elif "cell" in node and "vars" in node["cell"]:
                    keys = sorted(node["cell"]["vars"].keys(), key=lambda k: int(k))
                    saved_layers[lname] = [node["cell"]["vars"][k][:] for k in keys]

        # Match each trainable/stateful layer by order of class+shapes
        used = set()
        for layer in model.layers:
            target_ws = layer.get_weights()
            if not target_ws:
                continue
            target_shapes = [w.shape for w in target_ws]
            matched = None
            for lname, arrs in saved_layers.items():
                if lname in used or len(arrs) != len(target_ws):
                    continue
                if [a.shape for a in arrs] == target_shapes:
                    matched = (lname, arrs)
                    break
            if matched is None:
                # Keras 3 GRU stores biases as (2, 3*units) -> matches TF 2.15 GRU directly if same shape
                raise ValueError(
                    f"Could not match weights for layer '{layer.name}' with shapes {target_shapes} in {model_path}"
                )
            used.add(matched[0])
            layer.set_weights(matched[1])
    finally:
        tmp_path.unlink(missing_ok=True)

    return model


class _FastStaticRunner:
    """Ultra-fast pure-NumPy forward pass for Sequential Dense+BatchNorm+Dropout MLPs (~0.02 ms)."""

    def __init__(self, keras_model) -> None:
        self._ops = []
        for layer in keras_model.layers:
            cls = layer.__class__.__name__
            if cls in ("InputLayer", "Dropout"):
                continue
            if cls == "Dense":
                W, b = layer.get_weights()
                act = getattr(layer.activation, "__name__", "linear")
                self._ops.append(("dense", W.astype(np.float32), b.astype(np.float32), act))
            elif cls == "BatchNormalization":
                # TF BN weights order: [gamma, beta, moving_mean, moving_variance]
                gamma, beta, mean, var = layer.get_weights()
                eps = float(getattr(layer, "epsilon", 1e-3))
                scale = (gamma / np.sqrt(var + eps)).astype(np.float32)
                shift = (beta - mean * scale).astype(np.float32)
                self._ops.append(("bn", scale, shift))
            else:
                raise ValueError(f"Unsupported layer {cls} for _FastStaticRunner")
        self._keras_model = keras_model
        self.backend = "numpy-fast"

    def predict_probs(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, dtype=np.float32)
        if h.ndim == 1:
            h = h.reshape(1, -1)
        for op in self._ops:
            if op[0] == "dense":
                _, W, b, act = op
                h = h @ W + b
                if act == "relu":
                    np.maximum(h, 0.0, out=h)
                elif act == "softmax":
                    h = h - np.max(h, axis=1, keepdims=True)
                    np.exp(h, out=h)
                    h /= np.sum(h, axis=1, keepdims=True)
            else:
                _, scale, shift = op
                h = h * scale + shift
        return h[0]

    def __call__(self, x: np.ndarray, training: bool = False):
        del training
        out = self.predict_probs(x).reshape(1, -1)

        class _Out:
            def __init__(self, a):
                self._a = a

            def numpy(self):
                return self._a

        return _Out(out)


class _FastDynamicRunner:
    """Compiled tf.function wrapper eliminating Keras eager dispatch overhead on CPU."""

    def __init__(self, keras_model, seq_len: int, feature_dim: int) -> None:
        tf = _import_tf()
        self._keras_model = keras_model
        self.backend = "tf-compiled"

        @tf.function(
            input_signature=[tf.TensorSpec(shape=(1, seq_len, feature_dim), dtype=tf.float32)]
        )
        def _infer(x):
            return keras_model(x, training=False)

        # Warm up trace once at load time
        _infer(tf.zeros((1, seq_len, feature_dim), dtype=tf.float32))
        self._infer = _infer

    def predict_probs(self, x: np.ndarray) -> np.ndarray:
        return self._infer(np.asarray(x, dtype=np.float32)).numpy()[0]

    def __call__(self, x: np.ndarray, training: bool = False):
        del training
        return self._infer(np.asarray(x, dtype=np.float32))


def wrap_fast_model(model):
    """Wrap a Keras Sequential model with the fastest compatible CPU inference runner."""
    try:
        in_shape = model.input_shape
        if in_shape and len(in_shape) == 2:
            runner = _FastStaticRunner(model)
            # Sanity-check exact numerical parity against Keras
            probe = np.random.default_rng(0).normal(size=(1, int(in_shape[1]))).astype(np.float32)
            p_fast = runner.predict_probs(probe)
            p_keras = model(probe, training=False).numpy()[0]
            if np.allclose(p_fast, p_keras, atol=1e-4):
                return runner
        elif in_shape and len(in_shape) == 3:
            return _FastDynamicRunner(model, int(in_shape[1]), int(in_shape[2]))
    except Exception:
        pass
    return model


def load_trained_model(model_path: Path, labels_path: Path, fast: bool = True):
    """Load a saved Keras model (with Keras 3 -> TF 2.15 fallback) along with its label list."""
    tf = _import_tf()
    model_path = Path(model_path)
    labels_path = Path(labels_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Label map not found: {labels_path}")
    labels = load_label_map(labels_path)
    try:
        model = tf.keras.models.load_model(model_path)
    except (TypeError, ValueError) as exc:
        if "batch_shape" in str(exc) and zipfile.is_zipfile(model_path):
            model = _load_keras3_archive_compat(model_path, num_classes=len(labels))
        else:
            raise
    if fast:
        model = wrap_fast_model(model)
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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Nirmala UI", "Mangal", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    from sklearn.metrics import classification_report, confusion_matrix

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
