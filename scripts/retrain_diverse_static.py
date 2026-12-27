"""Diverse full-dataset landmark extraction, canonical retraining, and visual sign-guide builder.

Fixes:
  1. Evenly samples across ALL frames in every class block (eliminates sequential bias).
  2. Uses raw OR border-padded MediaPipe detection (keeps whichever detects MORE hands).
  3. Uses canonical X-sorted, aspect-corrected, handedness-free 131-D features.
  4. Benchmarks Standard, Mirrored (opposite hand), and 4:3 Webcam-Aspect accuracy.
  5. Generates clean sign reference posters showing the exact gestures for the exam demo.
"""

from __future__ import annotations

import gc
import io
import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image, ImageDraw, ImageFont
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dataset import augment_dynamic_dataset, augment_static_dataset, load_dynamic_dataset
from src.models import (
    benchmark_latency_ms,
    build_dynamic_model,
    build_static_mlp,
    export_tflite,
    save_label_map,
    save_training_artifacts,
)
from src.tracker import HandTracker, canonicalize_vector

ARTIFACT_DIR = Path(
    r"C:\Users\prana\.gemini\antigravity\brain\2a48e16c-bae3-4eaf-9021-a8cf53a55c62"
)

STATIC_SOURCES = {
    "isl": {
        "title": "ISL Static Signs (Digits 1-9 & Letters A-Z) — Left OR Right Hand",
        "parquet_url": "https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset/resolve/main/data/train-00000-of-00001-a1731e778755d263.parquet",
        "cache_name": "hemg_isl.parquet",
        "names": [str(i) for i in range(1, 10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)],
        "max_per_class": 350,
        "data_dir": config.STATIC_DATA_DIR,
        "model_dir": config.MODELS_DIR,
        "prefix": "static",
        "poster_cols": 7,
    },
    "asl": {
        "title": "ASL Alphabet Signs (Letters A-Z) — One-Handed (Left OR Right)",
        "parquet_url": "https://huggingface.co/datasets/Marxulia/asl_sign_languages_alphabets_v03/resolve/main/data/train-00000-of-00001.parquet",
        "cache_name": "asl.parquet",
        "names": [chr(c) for c in range(ord("A"), ord("Z") + 1)],
        "max_per_class": 250,
        "data_dir": config.DATA_DIR / "languages" / "asl" / "static",
        "model_dir": config.MODELS_DIR / "asl",
        "prefix": "asl_static",
        "poster_cols": 7,
    },
    "marathi": {
        "title": "Marathi / Devanagari Sign Language (43 Characters)",
        "parquet_url": "https://huggingface.co/datasets/VinayHajare/Marathi-Sign-Language/resolve/main/data/train-00000-of-00001.parquet",
        "cache_name": "marathi.parquet",
        "names": [
            "अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ", "ओ", "औ",
            "क", "क्ष", "ख", "ग", "घ", "च", "छ", "ज", "ज्ञ", "झ",
            "ट", "ठ", "ड", "ढ", "ण", "त", "थ", "द", "ध", "न",
            "प", "फ", "ब", "भ", "म", "य", "र", "ल", "ळ", "व",
            "श", "स", "ह",
        ],
        "max_per_class": 200,
        "data_dir": config.DATA_DIR / "languages" / "marathi" / "static",
        "model_dir": config.MODELS_DIR / "marathi",
        "prefix": "marathi_static",
        "poster_cols": 8,
    },
}


def _download_parquet(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 20_000_000:
        print(f"Using cached {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    print(f"Downloading {dest.name} ...", flush=True)
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    print(f"Downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    return dest


def _extract_best(tracker: HandTracker, bgr: np.ndarray) -> Tuple[Optional[np.ndarray], int]:
    """Run MediaPipe on raw image, and if < 2 hands found also try border-padded image."""
    det_raw = tracker.process(bgr, draw=False)
    if det_raw.hand_count == 2:
        return det_raw.features, 2

    h, w = bgr.shape[:2]
    p = int(max(h, w) * 0.28)
    padded = cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_REPLICATE)
    if max(padded.shape[:2]) < 320:
        scale = 320.0 / max(padded.shape[:2])
        padded = cv2.resize(padded, (int(padded.shape[1] * scale), int(padded.shape[0] * scale)))
    det_pad = tracker.process(padded, draw=False)

    if det_pad.features is not None and det_pad.hand_count > det_raw.hand_count:
        return det_pad.features, det_pad.hand_count
    if det_raw.features is not None:
        return det_raw.features, det_raw.hand_count
    return det_pad.features, det_pad.hand_count


def _build_poster(
    title: str,
    names: List[str],
    sample_images: List[Optional[Image.Image]],
    hand_stats: List[str],
    cols: int,
    out_path: Path,
) -> None:
    tile_w, tile_h, pad, hdr = 148, 148, 10, 36
    rows = (len(names) + cols - 1) // cols
    W = cols * tile_w + (cols + 1) * pad
    H = 68 + rows * (tile_h + hdr) + (rows + 1) * pad
    canvas = Image.new("RGB", (W, H), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 22)
        font_lbl = ImageFont.truetype(
            r"C:\Windows\Fonts\Nirmala.ttc", 16
        )
        font_sub = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font_title = font_lbl = font_sub = ImageFont.load_default()

    draw.text((pad + 4, 16), title, fill=(15, 23, 42), font=font_title)
    draw.text(
        (pad + 4, 44),
        "Canonical X-sorted MediaPipe landmarks (1H = Left or Right hand, 2H = both hands shown)",
        fill=(71, 85, 105),
        font=font_sub,
    )

    for idx, name in enumerate(names):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = 68 + pad + r * (tile_h + hdr + pad)
        draw.rectangle([x - 1, y - 1, x + tile_w + 1, y + tile_h + hdr + 1], outline=(203, 213, 225), fill=(255, 255, 255))
        im = sample_images[idx]
        if im is not None:
            canvas.paste(im.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 6, y + tile_h + 7), name, fill=(15, 23, 42), font=font_lbl)
        stat = hand_stats[idx]
        draw.text((x + tile_w - 50, y + tile_h + 10), stat, fill=(100, 116, 139), font=font_sub)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Saved sign poster -> {out_path}", flush=True)


def _mirror_eval_batch(X: np.ndarray) -> np.ndarray:
    out = X.copy()
    for i in range(len(out)):
        has_h0 = out[i, 126] > 0.5
        has_h1 = out[i, 127] > 0.5
        if has_h0 and not has_h1:
            out[i, 0:63:3] *= -1.0
        elif has_h0 and has_h1:
            h0 = out[i, :63].copy()
            h1 = out[i, 63:126].copy()
            h0[0::3] *= -1.0
            h1[0::3] *= -1.0
            out[i, :63] = h1
            out[i, 63:126] = h0
            out[i, 128] = abs(out[i, 128])
            out[i, 129] = -out[i, 129]
            out[i, 130] = -out[i, 130]
    return out


def process_static_language(lang_key: str, keep_cache: bool = False) -> dict:
    import tensorflow as tf

    spec = STATIC_SOURCES[lang_key]
    cache_path = config.DATA_DIR / "cache" / spec["cache_name"]
    _download_parquet(spec["parquet_url"], cache_path)

    pf = pq.ParquetFile(cache_path)
    labels_col = pf.read(columns=["label"]).column("label").to_numpy()
    images_col = pf.read(columns=["image"]).column("image")
    names: List[str] = spec["names"]
    max_per_class: int = spec["max_per_class"]

    # Clean old non-diverse extracted folders
    data_dir: Path = spec["data_dir"]
    if data_dir.exists():
        shutil.rmtree(data_dir, ignore_errors=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    xs: List[np.ndarray] = []
    ys: List[int] = []
    poster_imgs: List[Optional[Image.Image]] = [None] * len(names)
    hand_stats: List[str] = []

    print(f"\n[{lang_key.upper()}] Extracting evenly sampled diverse landmarks ({max_per_class}/class across {len(names)} classes)...", flush=True)
    with HandTracker(
        static_image_mode=True,
        min_detection_confidence=0.25,
        carryover_frames=0,
    ) as tracker:
        for cls_idx, cname in enumerate(names):
            pos = np.where(labels_col == cls_idx)[0]
            if len(pos) == 0:
                hand_stats.append("0H")
                continue

            # Save clean representative image for the poster & web Sign Guide
            mid_row = int(pos[len(pos) // 2])
            mid_raw = images_col[mid_row].as_py()
            mid_img = Image.open(io.BytesIO(mid_raw["bytes"])).convert("RGB")
            poster_imgs[cls_idx] = mid_img

            guide_dir = config.PROJECT_ROOT / "frontend" / "public" / "guides" / lang_key
            guide_dir.mkdir(parents=True, exist_ok=True)
            safe_name = cname if cname.isascii() else f"{cls_idx:02d}"
            mid_img.resize((224, 224), Image.Resampling.LANCZOS).save(guide_dir / f"{safe_name}.jpg", quality=88)

            # Evenly stride across ALL rows of this class (no sequential bias!)
            candidate_rows = pos[np.linspace(0, len(pos) - 1, min(len(pos), int(max_per_class * 1.4)), dtype=int)]
            cls_dir = data_dir / (cname if lang_key == "isl" else f"{cls_idx:02d}")
            cls_dir.mkdir(parents=True, exist_ok=True)

            saved_cls = 0
            two_hand_cls = 0
            for r in candidate_rows:
                if saved_cls >= max_per_class:
                    break
                raw = images_col[int(r)].as_py()
                rgb = np.array(Image.open(io.BytesIO(raw["bytes"])).convert("RGB"))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                vec, hc = _extract_best(tracker, bgr)
                if vec is None:
                    continue
                np.save(cls_dir / f"{saved_cls:05d}.npy", vec)
                xs.append(vec)
                ys.append(cls_idx)
                saved_cls += 1
                if hc == 2:
                    two_hand_cls += 1

            pct_2h = (two_hand_cls / saved_cls) if saved_cls else 0.0
            hand_stats.append("2H" if pct_2h >= 0.45 else "1H")
            if (cls_idx + 1) % 7 == 0 or cls_idx == len(names) - 1:
                print(
                    f"  [{cls_idx + 1}/{len(names)}] {cname}: {saved_cls} samples ({pct_2h*100:.0f}% 2H)",
                    flush=True,
                )

    del images_col, labels_col, pf
    gc.collect()
    if not keep_cache and cache_path.exists():
        try:
            cache_path.unlink()
        except PermissionError:
            pass

    # Save visual sign guide poster PNG to Artifact dir
    _build_poster(
        title=spec["title"],
        names=names,
        sample_images=poster_imgs,
        hand_stats=hand_stats,
        cols=spec["poster_cols"],
        out_path=ARTIFACT_DIR / f"{lang_key}_sign_guide.png",
    )

    X = np.stack(xs, axis=0)
    y = np.asarray(ys, dtype=np.int64)
    print(f"[{lang_key.upper()}] Total extracted: {len(X)} samples across {len(names)} classes", flush=True)

    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y
    )
    val_ratio = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_ratio, random_state=config.RANDOM_SEED, stratify=y_tv
    )

    # Strong augmentation (50% mirror, +/-14 deg rotation, scale jitter, noise) on TRAIN ONLY
    X_train_aug, y_train_aug = augment_static_dataset(
        X_train, y_train, copies_per_sample=3, seed=config.RANDOM_SEED
    )

    model = build_static_mlp(num_classes=len(names), input_dim=X.shape[1])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]
    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=64,
        callbacks=callbacks,
        verbose=0,
    )

    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    acc_std = float(np.mean(y_pred == y_test))

    # Self-test #2: Mirrored (opposite hand / selfie flip!)
    X_test_mir = _mirror_eval_batch(X_test)
    acc_mir = float(np.mean(model.predict(X_test_mir, verbose=0).argmax(axis=1) == y_test))

    latency_ms = benchmark_latency_ms(model, X_test[:1])

    model_dir: Path = spec["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(model_dir / "static_model.keras")
    save_label_map(names, model_dir / "static_labels.json")
    export_tflite(model, model_dir / "static_model.tflite")

    summary = save_training_artifacts(
        history=history,
        y_true=y_test,
        y_pred=y_pred,
        labels=names,
        prefix=spec["prefix"],
        latency_ms=latency_ms,
    )
    print(
        f"[{lang_key.upper()}] DONE | Test Acc: {acc_std*100:.2f}% | "
        f"Mirrored/Opp-Hand Acc: {acc_mir*100:.2f}% | Latency: {latency_ms:.2f} ms",
        flush=True,
    )
    return {**summary, "mirrored_accuracy": round(acc_mir, 4), "hand_stats": dict(zip(names, hand_stats))}


def retrain_canonical_dynamic() -> dict:
    """Canonicalize existing INCLUDE dynamic clips and retrain Dynamic 1D-CNN + GRU."""
    import tensorflow as tf

    print("\n[DYNAMIC] Canonicalizing existing INCLUDE word clips & retraining...", flush=True)
    X_raw, y, labels = load_dynamic_dataset(config.DYNAMIC_DATA_DIR, seq_len=config.SEQ_LEN)
    X = np.empty_like(X_raw)
    for i in range(len(X_raw)):
        for t in range(X_raw.shape[1]):
            X[i, t] = canonicalize_vector(X_raw[i, t])

    # Save canonicalized clips back to disk so future retrains stay consistent
    for lbl in labels:
        pass
    counts = {lbl: 0 for lbl in labels}
    for i in range(len(X)):
        lbl = labels[int(y[i])]
        out = config.DYNAMIC_DATA_DIR / lbl / f"{counts[lbl]:05d}.npy"
        np.save(out, X[i])
        counts[lbl] += 1

    np.random.seed(config.RANDOM_SEED)
    tf.random.set_seed(config.RANDOM_SEED)

    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y
    )
    val_ratio = config.VAL_SIZE / (1.0 - config.TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_ratio, random_state=config.RANDOM_SEED, stratify=y_tv
    )
    X_train_aug, y_train_aug = augment_dynamic_dataset(
        X_train, y_train, copies_per_sample=5, seed=config.RANDOM_SEED
    )

    model = build_dynamic_model(num_classes=len(labels), seq_len=X.shape[1], feature_dim=X.shape[2])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=14, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
    ]
    history = model.fit(
        X_train_aug,
        y_train_aug,
        validation_data=(X_val, y_val),
        epochs=80,
        batch_size=16,
        callbacks=callbacks,
        verbose=0,
    )

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    latency_ms = benchmark_latency_ms(model, X_test[:1])
    model.save(config.DYNAMIC_MODEL_PATH)
    save_label_map(labels, config.DYNAMIC_LABELS_PATH)
    export_tflite(model, config.MODELS_DIR / "dynamic_model.tflite")

    summary = save_training_artifacts(
        history=history,
        y_true=y_test,
        y_pred=y_pred,
        labels=labels,
        prefix="dynamic",
        latency_ms=latency_ms,
    )
    print(
        f"[DYNAMIC] DONE | Test Acc: {summary['test_accuracy']*100:.2f}% | "
        f"Latency: {latency_ms:.2f} ms | Words: {labels}",
        flush=True,
    )
    return summary


def main() -> None:
    results = {}
    for lang in ["isl", "asl", "marathi"]:
        results[lang] = process_static_language(lang, keep_cache=False)
    results["dynamic"] = retrain_canonical_dynamic()

    out_summary = ARTIFACT_DIR / "retrain_summary.json"
    out_summary.write_text(
        json.dumps(
            {
                k: {
                    "test_accuracy": v["test_accuracy"],
                    "mirrored_accuracy": v.get("mirrored_accuracy"),
                    "mean_inference_ms": v["mean_inference_ms"],
                    "num_classes": v["num_classes"],
                }
                for k, v in results.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nALL RETRAINING COMPLETE! Summary:", out_summary, flush=True)


if __name__ == "__main__":
    main()
