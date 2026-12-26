"""Download and extract 30x131 dynamic word clips from the INCLUDE dataset (HuggingFace mirror).

Only normalized (30, 131) .npy landmark sequences are saved to data/dynamic/.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dataset import save_dynamic_clip
from src.tracker import HandTracker

HF_BASE = "https://huggingface.co/datasets/manojkumarcs/INCLUDE_Dataset/resolve/main"
DEFAULT_ARCHIVES = ["Greetings.rar"]
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def _clean_word_label(folder_name: str) -> str:
    cleaned = re.sub(r"^\d+\.\s*", "", folder_name).strip()
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned).strip("_").upper()
    return cleaned


def _download_archive(filename: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"Using cached archive: {dest}", flush=True)
        return dest

    url = f"{HF_BASE}/{filename}"
    print(f"Downloading {filename} from HuggingFace...", flush=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        last_pct = -5
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=262_144):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = int((downloaded / total) * 100)
                        if pct >= last_pct + 5 or pct == 100:
                            last_pct = pct
                            print(
                                f"  {filename}: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct}%)",
                                flush=True,
                            )
        tmp.replace(dest)
    return dest


def _extract_archive(archive_path: Path, extract_root: Path) -> None:
    extract_root.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {archive_path.name} ...", flush=True)
    if archive_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_root)
        return

    # Find 7z (in PATH or Conda bin/Library/bin) or fall back to tar
    candidates = [
        shutil.which("7z"),
        str(Path(sys.executable).parent / "bin" / "7z.exe"),
        str(Path(sys.executable).parent / "Library" / "bin" / "7z.exe"),
        shutil.which("tar"),
    ]
    for tool in candidates:
        if not tool or not Path(tool).exists():
            continue
        if Path(tool).name.lower().startswith("7z"):
            res = subprocess.run([tool, "x", "-y", f"-o{extract_root}", str(archive_path)], capture_output=True, text=True)
        else:
            res = subprocess.run([tool, "-xf", str(archive_path), "-C", str(extract_root)], capture_output=True, text=True)
        if res.returncode == 0:
            return
    raise RuntimeError(f"Failed to extract {archive_path}. Install 7zip or unrar.")


def _extract_video_clip(
    video_path: Path, tracker: HandTracker, seq_len: int = config.SEQ_LEN
) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 8:
        return None

    sample_count = min(len(frames), 45)
    indices = np.linspace(0, len(frames) - 1, sample_count, dtype=int)

    tracker.reset_carryover()
    vecs = []
    for idx in indices:
        det = tracker.process(frames[idx], draw=False)
        if det.features is not None:
            vecs.append(det.features)

    if len(vecs) < 8:
        return None

    arr = np.stack(vecs, axis=0)
    if len(arr) == seq_len:
        return arr.astype(np.float32)

    idx_old = np.linspace(0, len(arr) - 1, len(arr))
    idx_new = np.linspace(0, len(arr) - 1, seq_len)
    out = np.empty((seq_len, config.FEATURE_DIM), dtype=np.float32)
    for d in range(config.FEATURE_DIM):
        out[:, d] = np.interp(idx_new, idx_old, arr[:, d])
    out[:, 126] = (out[:, 126] >= 0.5).astype(np.float32)
    out[:, 127] = (out[:, 127] >= 0.5).astype(np.float32)
    return out


def process_archive(
    archive_path: Path,
    extract_root: Path,
    dest_dir: Path = config.DYNAMIC_DATA_DIR,
    max_clips_per_word: int = 30,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    if dest_dir.exists():
        for cdir in dest_dir.iterdir():
            if cdir.is_dir():
                counts[cdir.name] = len(list(cdir.glob("*.npy")))

    _extract_archive(archive_path, extract_root)

    videos = sorted(
        p for p in extract_root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    print(f"Found {len(videos)} videos. Extracting 30x131 landmarks...", flush=True)

    saved = 0
    skipped = 0
    with HandTracker(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.4,
        carryover_frames=2,
    ) as tracker:
        for i, vp in enumerate(videos, 1):
            folder = vp.parent.name
            if folder.isdigit() and vp.parent.parent != extract_root:
                folder = vp.parent.parent.name
            word = _clean_word_label(folder)
            if not word or counts[word] >= max_clips_per_word:
                continue

            clip = _extract_video_clip(vp, tracker=tracker, seq_len=config.SEQ_LEN)
            if clip is None:
                skipped += 1
                continue

            save_dynamic_clip(word, clip, data_dir=dest_dir)
            counts[word] += 1
            saved += 1
            if i % 15 == 0 or i == len(videos):
                print(
                    f"  [{i}/{len(videos)}] Saved clips: {saved} | Skipped: {skipped} | Words: {sum(1 for v in counts.values() if v > 0)}",
                    flush=True,
                )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & extract INCLUDE dynamic word clips")
    parser.add_argument("--archives", nargs="+", default=DEFAULT_ARCHIVES)
    parser.add_argument("--max-clips", type=int, default=30)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    cache_dir = config.DATA_DIR / "cache"
    extract_dir = cache_dir / "include_extracted"

    counts: Counter[str] = Counter()
    for name in args.archives:
        apath = cache_dir / name
        _download_archive(name, apath)
        counts = process_archive(apath, extract_dir, max_clips_per_word=args.max_clips)
        if not args.keep_cache:
            apath.unlink(missing_ok=True)
            shutil.rmtree(extract_dir, ignore_errors=True)

    print("\nDynamic dataset summary:", flush=True)
    for w, c in sorted(counts.items()):
        if c > 0:
            print(f"  {w}: {c} clips", flush=True)


if __name__ == "__main__":
    main()
