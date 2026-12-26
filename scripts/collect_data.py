"""Fast ISL dataset collector (auto-burst webcam) and image-folder importer."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.dataset import import_image_folder, save_dynamic_clip, save_static_sample
from src.tracker import HandTracker


def _draw_status(
    frame: np.ndarray,
    title: str,
    subtitle: str,
    progress: float = 0.0,
    color=(0, 220, 120),
) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 72), (20, 20, 25), -1)
    cv2.putText(frame, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    cv2.putText(frame, subtitle, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 210), 1)
    if progress > 0:
        bar_w = int((w - 28) * min(1.0, progress))
        cv2.rectangle(frame, (14, h - 24), (w - 14, h - 10), (50, 50, 60), -1)
        cv2.rectangle(frame, (14, h - 24), (14 + bar_w, h - 10), color, -1)


def collect_static(
    label: str,
    num_samples: int,
    camera_index: int = config.CAMERA_INDEX,
    countdown: float = config.COUNTDOWN_SECONDS,
) -> None:
    label = label.upper()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera not found. Check your webcam connection.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    existing = len(list((config.STATIC_DATA_DIR / label).glob("*.npy")))
    print(f"[STATIC] Label={label} | Existing={existing} | Target new={num_samples}")
    print("Controls: SPACE = start auto-burst capture | Q = quit")

    state = "idle"  # idle -> countdown -> recording
    countdown_start = 0.0
    captured = 0

    try:
        with HandTracker() as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                det = tracker.process(frame, draw=True)
                vis = det.annotated
                now = time.perf_counter()

                if state == "idle":
                    _draw_status(
                        vis,
                        f"STATIC: {label} (saved: {existing + captured})",
                        "Show sign & press SPACE to auto-capture | Q to quit",
                    )
                elif state == "countdown":
                    remaining = max(0.0, countdown - (now - countdown_start))
                    _draw_status(
                        vis,
                        f"GET READY: {label}",
                        f"Starting in {remaining:.1f}s...",
                        progress=1.0 - (remaining / max(countdown, 1e-4)),
                        color=(0, 180, 255),
                    )
                    if remaining <= 0.0:
                        state = "recording"
                elif state == "recording":
                    if det.features is not None:
                        save_static_sample(label, det.features)
                        captured += 1
                    _draw_status(
                        vis,
                        f"RECORDING: {label} ({captured}/{num_samples})",
                        "Move slightly for variety | Keep hand visible",
                        progress=captured / max(num_samples, 1),
                        color=(0, 220, 120),
                    )
                    if captured >= num_samples:
                        print(f"Done! Saved {captured} new samples for '{label}'.")
                        break

                cv2.imshow("ISL Data Collector (Static)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" ") and state == "idle":
                    state = "countdown"
                    countdown_start = time.perf_counter()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def collect_dynamic(
    label: str,
    num_clips: int,
    seq_len: int = config.SEQ_LEN,
    camera_index: int = config.CAMERA_INDEX,
    countdown: float = 1.5,
) -> None:
    label = label.upper()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera not found. Check your webcam connection.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    existing = len(list((config.DYNAMIC_DATA_DIR / label).glob("*.npy")))
    print(f"[DYNAMIC] Word={label} | Existing clips={existing} | Target new={num_clips}")
    print("Controls: SPACE = record next clip | Q = quit")

    state = "idle"
    countdown_start = 0.0
    clips_done = 0
    current_clip = []

    try:
        with HandTracker() as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                det = tracker.process(frame, draw=True)
                vis = det.annotated
                now = time.perf_counter()

                if state == "idle":
                    _draw_status(
                        vis,
                        f"DYNAMIC WORD: {label} ({clips_done}/{num_clips})",
                        "Press SPACE to record a clip | Q to quit",
                    )
                elif state == "countdown":
                    remaining = max(0.0, countdown - (now - countdown_start))
                    _draw_status(
                        vis,
                        f"CLIP {clips_done + 1}/{num_clips}: {label}",
                        f"Perform sign in {remaining:.1f}s...",
                        progress=1.0 - (remaining / max(countdown, 1e-4)),
                        color=(0, 180, 255),
                    )
                    if remaining <= 0.0:
                        state = "recording"
                        current_clip = []
                elif state == "recording":
                    vec = (
                        det.features
                        if det.features is not None
                        else np.zeros(config.FEATURE_DIM, dtype=np.float32)
                    )
                    current_clip.append(vec)
                    _draw_status(
                        vis,
                        f"RECORDING CLIP {clips_done + 1}/{num_clips}: {label}",
                        f"Frame {len(current_clip)}/{seq_len}",
                        progress=len(current_clip) / max(seq_len, 1),
                        color=(50, 90, 255),
                    )
                    if len(current_clip) >= seq_len:
                        save_dynamic_clip(label, np.stack(current_clip, axis=0))
                        clips_done += 1
                        current_clip = []
                        if clips_done >= num_clips:
                            print(f"Done! Saved {clips_done} clips for '{label}'.")
                            break
                        state = "idle"

                cv2.imshow("ISL Data Collector (Dynamic)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" ") and state == "idle":
                    state = "countdown"
                    countdown_start = time.perf_counter()
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="ISL Dataset Collector & Image Importer")
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    parser.add_argument("--label", type=str, help="Sign label (e.g. A, B, 5, HELLO)")
    parser.add_argument("--samples", type=int, default=config.STATIC_SAMPLES_PER_CLASS)
    parser.add_argument("--clips", type=int, default=config.DYNAMIC_CLIPS_PER_CLASS)
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument(
        "--import-images",
        type=str,
        help="Path to a <class>/<image> folder (e.g. Kaggle ISL dataset) to convert to .npy",
    )
    parser.add_argument("--max-per-class", type=int, default=200)
    args = parser.parse_args()

    if args.import_images:
        print(f"Importing landmarks from: {args.import_images}")
        saved, skipped = import_image_folder(
            Path(args.import_images), max_per_class=args.max_per_class
        )
        print(f"Finished import: saved={saved}, skipped(no hand/unreadable)={skipped}")
        return

    if not args.label:
        parser.error("--label is required when recording from webcam.")

    if args.mode == "static":
        collect_static(args.label, num_samples=args.samples, camera_index=args.camera)
    else:
        collect_dynamic(args.label, num_clips=args.clips, camera_index=args.camera)


if __name__ == "__main__":
    main()
