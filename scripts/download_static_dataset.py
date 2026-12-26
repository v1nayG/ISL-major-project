"""Download and extract 131-D MediaPipe landmarks from the public HuggingFace ISL dataset.

Dataset: Hemg/Indian_sign_language_dataset (35 classes: 1-9 and A-Z).
Only normalized 131-D .npy landmark vectors are saved to data/static/.
"""

from __future__ import annotations

import argparse
import io
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import requests
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dataset import save_static_sample
from src.tracker import HandTracker

PARQUET_URL = (
    "https://huggingface.co/datasets/Hemg/Indian_sign_language_dataset/"
    "resolve/main/data/train-00000-of-00001-a1731e778755d263.parquet"
)

# Exact label index -> class name mapping from Hemg/Indian_sign_language_dataset
HEMG_NAMES = [str(i) for i in range(1, 10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def download_parquet(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 200_000_000:
        print(f"Using cached parquet: {dest}")
        return dest

    print(f"Downloading dataset (~292 MB) to {dest} ...")
    with requests.get(PARQUET_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = (downloaded / total) * 100
                        print(f"\r  Downloaded {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end="", flush=True)
        print()
        tmp.replace(dest)
    return dest


def extract_from_parquet(
    parquet_path: Path,
    dest_dir: Path = config.STATIC_DATA_DIR,
    max_per_class: int = 200,
    min_det_conf: float = 0.5,
) -> None:
    pf = pq.ParquetFile(parquet_path)
    counts: Counter[str] = Counter()
    skipped = 0

    # Account for any already-saved samples so re-runs are idempotent
    for name in HEMG_NAMES:
        cdir = dest_dir / name
        if cdir.exists():
            counts[name] = len(list(cdir.glob("*.npy")))

    with HandTracker(
        static_image_mode=True,
        min_detection_confidence=min_det_conf,
        carryover_frames=0,
    ) as tracker:
        for batch in pf.iter_batches(batch_size=256, columns=["image", "label"]):
            images = batch.column("image").to_pylist()
            labels = batch.column("label").to_pylist()

            for img_dict, lbl_idx in zip(images, labels):
                label = HEMG_NAMES[int(lbl_idx)]
                if counts[label] >= max_per_class:
                    continue

                raw_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
                pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                rgb = np.array(pil_img)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                det = tracker.process(bgr, draw=False)
                if det.features is None:
                    skipped += 1
                    continue

                save_static_sample(label, det.features, data_dir=dest_dir)
                counts[label] += 1

            total_saved = sum(counts.values())
            done_classes = sum(1 for n in HEMG_NAMES if counts[n] >= max_per_class)
            print(
                f"\r  Extracted: {total_saved} samples | Complete classes: {done_classes}/{len(HEMG_NAMES)} | Skipped (no hand): {skipped}",
                end="",
                flush=True,
            )
            if done_classes == len(HEMG_NAMES):
                break
    print()

    print("\nPer-class sample counts:")
    for name in HEMG_NAMES:
        print(f"  {name}: {counts[name]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & extract Hemg ISL static dataset")
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--keep-cache", action="store_true", help="Keep downloaded .parquet cache file")
    args = parser.parse_args()

    cache_file = config.DATA_DIR / "cache" / "hemg_isl.parquet"
    download_parquet(cache_file)
    extract_from_parquet(cache_file, max_per_class=args.max_per_class)

    if not args.keep_cache and cache_file.exists():
        cache_file.unlink()
        print(f"Removed temporary cache {cache_file}")


if __name__ == "__main__":
    main()
