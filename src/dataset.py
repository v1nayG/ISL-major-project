"""Dataset loading, landmark augmentation, saving, and image-folder importing."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from src.tracker import HandTracker


def _rotate_hand_2d(hand_63: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate a flattened (63,) normalized hand around the wrist (origin) in the XY plane."""
    pts = hand_63.reshape(config.LANDMARKS_PER_HAND, config.COORDS_PER_LANDMARK).copy()
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    x = pts[:, 0].copy()
    y = pts[:, 1].copy()
    pts[:, 0] = c * x - s * y
    pts[:, 1] = s * x + c * y
    return pts.reshape(-1)


def augment_static_vector(vec: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augment a single 131-D static landmark vector without altering its label."""
    out = vec.astype(np.float32).copy()
    left_present = out[126] > 0.5
    right_present = out[127] > 0.5

    angle = float(rng.uniform(-np.deg2rad(10.0), np.deg2rad(10.0)))
    scale = float(rng.uniform(0.92, 1.08))

    if left_present:
        hand = _rotate_hand_2d(out[:63], angle) * scale
        hand += rng.normal(0.0, 0.012, size=hand.shape).astype(np.float32)
        out[:63] = hand

    if right_present:
        hand = _rotate_hand_2d(out[63:126], angle) * scale
        hand += rng.normal(0.0, 0.012, size=hand.shape).astype(np.float32)
        out[63:126] = hand

    if left_present and right_present:
        # Rotate inter-wrist delta with the same small angle and scale jitter
        dx, dy, dz = out[128], out[129], out[130]
        c, s = np.cos(angle), np.sin(angle)
        out[128] = (c * dx - s * dy) * scale + float(rng.normal(0.0, 0.02))
        out[129] = (s * dx + c * dy) * scale + float(rng.normal(0.0, 0.02))
        out[130] = dz * scale + float(rng.normal(0.0, 0.02))

    # Optional horizontal mirror with left/right hand swap (30% chance)
    if rng.random() < 0.30:
        left_copy = out[:63].copy()
        right_copy = out[63:126].copy()
        left_copy[0::3] *= -1.0
        right_copy[0::3] *= -1.0
        out[:63] = right_copy
        out[63:126] = left_copy
        out[126], out[127] = out[127], out[126]
        # Swapping left & right flips inter-wrist delta direction and X sign
        out[128] = out[128]
        out[129] = -out[129]
        out[130] = -out[130]

    return out


def augment_static_dataset(
    X: np.ndarray,
    y: np.ndarray,
    copies_per_sample: int = 2,
    seed: int = config.RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate augmented copies for the training split only (prevents data leakage)."""
    if copies_per_sample <= 0 or len(X) == 0:
        return X, y
    rng = np.random.default_rng(seed)
    aug_X = [X]
    aug_y = [y]
    for _ in range(copies_per_sample):
        batch = np.stack([augment_static_vector(v, rng) for v in X], axis=0)
        aug_X.append(batch)
        aug_y.append(y)
    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def augment_dynamic_sequence(
    seq: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Augment a (T, 131) sequence with consistent spatial transform + slight time warp."""
    T, D = seq.shape
    out = seq.astype(np.float32).copy()

    angle = float(rng.uniform(-np.deg2rad(8.0), np.deg2rad(8.0)))
    scale = float(rng.uniform(0.93, 1.07))
    mirror = rng.random() < 0.30

    for t in range(T):
        frame = out[t]
        lp = frame[126] > 0.5
        rp = frame[127] > 0.5
        if lp:
            frame[:63] = _rotate_hand_2d(frame[:63], angle) * scale
            frame[:63] += rng.normal(0.0, 0.008, size=63).astype(np.float32)
        if rp:
            frame[63:126] = _rotate_hand_2d(frame[63:126], angle) * scale
            frame[63:126] += rng.normal(0.0, 0.008, size=63).astype(np.float32)
        if lp and rp:
            dx, dy, dz = frame[128], frame[129], frame[130]
            c, s = np.cos(angle), np.sin(angle)
            frame[128] = (c * dx - s * dy) * scale
            frame[129] = (s * dx + c * dy) * scale
            frame[130] = dz * scale
        if mirror:
            lc = frame[:63].copy()
            rc = frame[63:126].copy()
            lc[0::3] *= -1.0
            rc[0::3] *= -1.0
            frame[:63], frame[63:126] = rc, lc
            frame[126], frame[127] = frame[127], frame[126]
            frame[129] *= -1.0
            frame[130] *= -1.0

    # Slight temporal speed jitter by linear resampling
    speed = float(rng.uniform(0.85, 1.15))
    src_len = max(2, int(round(T * speed)))
    if src_len != T:
        idx_old = np.linspace(0, T - 1, T)
        idx_new = np.clip(np.linspace(0, T - 1, src_len), 0, T - 1)
        warped = np.empty((src_len, D), dtype=np.float32)
        for d in range(D):
            warped[:, d] = np.interp(idx_new, idx_old, out[:, d])
        # Resample back to fixed T
        idx_final = np.linspace(0, src_len - 1, T)
        resampled = np.empty((T, D), dtype=np.float32)
        for d in range(D):
            resampled[:, d] = np.interp(idx_final, np.arange(src_len), warped[:, d])
        # Keep binary presence flags crisp
        resampled[:, 126] = (resampled[:, 126] >= 0.5).astype(np.float32)
        resampled[:, 127] = (resampled[:, 127] >= 0.5).astype(np.float32)
        out = resampled

    return out


def augment_dynamic_dataset(
    X: np.ndarray,
    y: np.ndarray,
    copies_per_sample: int = 3,
    seed: int = config.RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate augmented copies for the dynamic training split only."""
    if copies_per_sample <= 0 or len(X) == 0:
        return X, y
    rng = np.random.default_rng(seed)
    aug_X = [X]
    aug_y = [y]
    for _ in range(copies_per_sample):
        batch = np.stack([augment_dynamic_sequence(s, rng) for s in X], axis=0)
        aug_X.append(batch)
        aug_y.append(y)
    return np.concatenate(aug_X, axis=0), np.concatenate(aug_y, axis=0)


def load_static_dataset(
    data_dir: Path = config.STATIC_DATA_DIR,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load all (131,) .npy samples from class subfolders inside data_dir."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Static data directory not found: {data_dir}")

    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    labels: List[str] = []
    xs: List[np.ndarray] = []
    ys: List[int] = []

    for cdir in class_dirs:
        files = sorted(cdir.glob("*.npy"))
        if not files:
            continue
        label_idx = len(labels)
        labels.append(cdir.name)
        for fp in files:
            arr = np.load(fp).astype(np.float32)
            if arr.shape == (config.FEATURE_DIM,):
                xs.append(arr)
                ys.append(label_idx)

    if not xs:
        raise ValueError(
            f"No valid ({config.FEATURE_DIM},) .npy samples found in {data_dir}."
        )
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), labels


def load_dynamic_dataset(
    data_dir: Path = config.DYNAMIC_DATA_DIR,
    seq_len: int = config.SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load all (seq_len, 131) .npy clips from class subfolders inside data_dir."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dynamic data directory not found: {data_dir}")

    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    labels: List[str] = []
    xs: List[np.ndarray] = []
    ys: List[int] = []

    for cdir in class_dirs:
        files = sorted(cdir.glob("*.npy"))
        if not files:
            continue
        label_idx = len(labels)
        labels.append(cdir.name)
        for fp in files:
            arr = np.load(fp).astype(np.float32)
            if arr.shape == (seq_len, config.FEATURE_DIM):
                xs.append(arr)
                ys.append(label_idx)

    if not xs:
        raise ValueError(
            f"No valid ({seq_len}, {config.FEATURE_DIM}) .npy clips found in {data_dir}."
        )
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), labels


def save_static_sample(
    label: str, vec: np.ndarray, data_dir: Path = config.STATIC_DATA_DIR
) -> Path:
    """Save a single (131,) landmark vector as .npy under data_dir/<label>/."""
    target_dir = Path(data_dir) / label.upper()
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(target_dir.glob("*.npy")))
    out_path = target_dir / f"{existing:05d}.npy"
    np.save(out_path, np.asarray(vec, dtype=np.float32))
    return out_path


def save_dynamic_clip(
    label: str, clip: np.ndarray, data_dir: Path = config.DYNAMIC_DATA_DIR
) -> Path:
    """Save a (seq_len, 131) clip as .npy under data_dir/<label>/."""
    target_dir = Path(data_dir) / label.upper()
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = len(list(target_dir.glob("*.npy")))
    out_path = target_dir / f"{existing:05d}.npy"
    np.save(out_path, np.asarray(clip, dtype=np.float32))
    return out_path


def import_image_folder(
    source_dir: Path,
    dest_dir: Path = config.STATIC_DATA_DIR,
    max_per_class: Optional[int] = 200,
) -> Tuple[int, int]:
    """Extract MediaPipe 131-D landmarks from a folder of <class>/<image> files.

    Useful for importing public Kaggle ISL alphabet image datasets cleanly.
    Returns:
        (saved_count, skipped_count)
    """
    source_dir = Path(source_dir)
    if not source_dir.exists():
        raise FileNotFoundError(f"Source image directory not found: {source_dir}")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    saved = 0
    skipped = 0

    with HandTracker(static_image_mode=True, carryover_frames=0) as tracker:
        for cdir in sorted([d for d in source_dir.iterdir() if d.is_dir()]):
            label = cdir.name.upper()
            images = sorted([p for p in cdir.iterdir() if p.suffix.lower() in exts])
            if max_per_class is not None:
                images = images[:max_per_class]
            for img_path in images:
                img = cv2.imread(str(img_path))
                if img is None:
                    skipped += 1
                    continue
                det = tracker.process(img, draw=False)
                if det.features is None:
                    skipped += 1
                    continue
                save_static_sample(label, det.features, data_dir=dest_dir)
                saved += 1

    return saved, skipped
