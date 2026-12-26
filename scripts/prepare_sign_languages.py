"""Download, extract 131-D landmarks, and train static models for additional sign languages.

Supported datasets on HuggingFace:
  - asl     : Marxulia/asl_sign_languages_alphabets_v03 (26 classes A-Z, ~74 MB)
  - marathi : VinayHajare/Marathi-Sign-Language (43 Devanagari classes, ~241 MB)
  - hindi   : Vedant3907/Hindi-Sign-Language-Dataset (29 Devanagari classes, ~439 MB)
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dataset import augment_static_dataset, load_static_dataset
from src.models import (
    benchmark_latency_ms,
    build_static_mlp,
    export_tflite,
    save_label_map,
    save_training_artifacts,
)
from src.tracker import HandTracker

DATASETS = {
    "asl": {
        "repo": "Marxulia/asl_sign_languages_alphabets_v03",
        "parquet_url": "https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03/resolve/main/data/train-00000-of-00001.parquet",
        "names": [chr(c) for c in range(ord("A"), ord("Z") + 1)],
        "max_per_class": 150,
    },
    "marathi": {
        "repo": "VinayHajare/Marathi-Sign-Language",
        "parquet_url": "https://huggingface.co/datasets/VinayHajare/Marathi-Sign-Language/resolve/main/data/train-00000-of-00001.parquet",
        "names": [
            "अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ",
            "क", "क्ष", "ख", "ग", "घ", "च", "छ", "ज", "ज्ञ", "झ",
            "ट", "ठ", "ड", "ढ", "ण", "त", "थ", "द", "ध", "न",
            "प", "फ", "ब", "भ", "म", "य", "र", "ल", "ळ", "व",
            "श", "स", "ह",
        ],
        "max_per_class": 150,
    },
    "hindi": {
        "repo": "Vedant3907/Hindi-Sign-Language-Dataset",
        "parquet_url": "https://huggingface.co/datasets/Vedant3907/Hindi-Sign-Language-Dataset/resolve/main/data/train-00000-of-00001.parquet",
        "names": [
            "ऋ", "क", "ख", "ग", "घ", "ङ", "च", "छ", "ज", "झ",
            "ट", "ठ", "ढ", "ण", "त", "थ", "द", "न", "प", "फ",
            "ब", "भ", "म", "य", "र", "ल", "व", "स", "ह",
        ],
        "max_per_class": 150,
    },
}


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return dest
    print(f"Downloading {dest.name} ...", flush=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        last_pct = -10
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=262_144):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = int((downloaded / total) * 100)
                        if pct >= last_pct + 10 or pct == 100:
                            last_pct = pct
                            print(
                                f"  {dest.name}: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)",
                                flush=True,
                            )
        tmp.replace(dest)
    return dest


def _fetch_hf_names(repo: str, fallback: list[str]) -> list[str]:
    try:
        info = requests.get(f"https://huggingface.co/api/datasets/{repo}", timeout=15).json()
        features = info.get("cardData", {}).get("dataset_info", {}).get("features", [])
        for feat in features:
            if feat.get("name") == "label":
                names_map = feat.get("dtype", {}).get("class_label", {}).get("names", {})
                if names_map:
                    return [names_map[str(i)] for i in range(len(names_map))]
    except Exception:
        pass
    return fallback


def prepare_one(lang_id: str, keep_cache: bool = False) -> dict:
    import tensorflow as tf

    spec = DATASETS[lang_id]
    names = _fetch_hf_names(spec["repo"], spec["names"])
    max_per_class = spec["max_per_class"]

    data_dir = config.DATA_DIR / "languages" / lang_id / "static"
    model_dir = config.MODELS_DIR / lang_id
    cache_path = config.DATA_DIR / "cache" / f"{lang_id}.parquet"

    _download(spec["parquet_url"], cache_path)

    # Use ASCII-safe folder names idx_00..idx_NN with a class_names.json map if Unicode,
    # while saving human-readable labels in static_labels.json.
    data_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(cache_path)
    counts: Counter[str] = Counter()
    skipped = 0

    for idx, cname in enumerate(names):
        cdir = data_dir / f"{idx:02d}"
        if cdir.exists():
            counts[cname] = len(list(cdir.glob("*.npy")))

    with HandTracker(
        static_image_mode=True,
        min_detection_confidence=0.45,
        carryover_frames=0,
    ) as tracker:
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
            images = batch.column("image").to_pylist()
            labels = batch.column("label").to_pylist()
            for img_dict, lbl_idx in zip(images, labels):
                idx = int(lbl_idx)
                if idx < 0 or idx >= len(names):
                    continue
                cname = names[idx]
                if counts[cname] >= max_per_class:
                    continue

                raw_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                det = tracker.process(bgr, draw=False)
                if det.features is None:
                    skipped += 1
                    continue

                cdir = data_dir / f"{idx:02d}"
                cdir.mkdir(parents=True, exist_ok=True)
                np.save(cdir / f"{counts[cname]:05d}.npy", det.features)
                counts[cname] += 1

            done_classes = sum(1 for n in names if counts[n] >= max_per_class)
            if done_classes == len(names):
                break

    del pf
    gc.collect()
    if not keep_cache and cache_path.exists():
        try:
            cache_path.unlink()
        except PermissionError:
            pass

    print(
        f"[{lang_id.upper()}] Extracted {sum(counts.values())} samples across "
        f"{sum(1 for v in counts.values() if v > 0)}/{len(names)} classes (skipped={skipped})",
        flush=True,
    )

    # Load extracted samples and map directory index -> human-readable class name
    X, y_raw, dir_names = load_static_dataset(data_dir)
    human_labels = [names[int(d)] for d in dir_names]

    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)

    stratify_all = y_raw if np.min(np.bincount(y_raw)) >= 3 else None
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y_raw, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=stratify_all
    )
    val_ratio = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    stratify_tv = y_tv if np.min(np.bincount(y_tv)) >= 2 else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_ratio, random_state=config.RANDOM_SEED, stratify=stratify_tv
    )

    X_train_aug, y_train_aug = augment_static_dataset(
        X_train, y_train, copies_per_sample=2, seed=config.RANDOM_SEED
    )

    model = build_static_mlp(num_classes=len(human_labels), input_dim=X.shape[1])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-5),
    ]
    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=config.STATIC_EPOCHS,
        batch_size=config.STATIC_BATCH_SIZE,
        callbacks=callbacks,
        verbose=0,
    )

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    latency_ms = benchmark_latency_ms(model, X_test[:1])

    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / "static_model.keras")
    save_label_map(human_labels, model_dir / "static_labels.json")
    export_tflite(model, model_dir / "static_model.tflite")

    summary = save_training_artifacts(
        history=history,
        y_true=y_test,
        y_pred=y_pred,
        labels=human_labels,
        prefix=f"{lang_id}_static",
        latency_ms=latency_ms,
    )
    print(
        f"[{lang_id.upper()}] Accuracy: {summary['test_accuracy'] * 100:.2f}% | "
        f"Classes: {len(human_labels)} | Latency: {summary['mean_inference_ms']:.2f} ms",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare & train additional sign languages")
    parser.add_argument("--langs", nargs="+", default=["asl", "marathi", "hindi"], choices=list(DATASETS.keys()))
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    for lang_id in args.langs:
        prepare_one(lang_id, keep_cache=args.keep_cache)


if __name__ == "__main__":
    main()
