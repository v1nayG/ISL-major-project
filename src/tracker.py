"""Hand tracking and 131-D wrist-relative, palm-scale feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

import config

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover - runtime dependency check
    mp = None
    _MP_IMPORT_ERROR = exc
else:
    _MP_IMPORT_ERROR = None


def _normalize_single_hand(landmarks: np.ndarray) -> Tuple[np.ndarray, float]:
    """Normalize (21, 3) landmarks relative to wrist and scaled by palm size.

    Returns:
        (flat_63, palm_scale)
    """
    pts = np.asarray(landmarks, dtype=np.float32)
    wrist = pts[0]
    relative = pts - wrist

    # Palm scale = distance from wrist (0) to middle finger MCP (9)
    palm_scale = float(np.linalg.norm(relative[9]))
    if palm_scale < 1e-5:
        palm_scale = float(np.max(np.linalg.norm(relative, axis=1)))
    if palm_scale < 1e-6:
        return np.zeros(config.HAND_VEC_SIZE, dtype=np.float32), 1.0

    normalized = relative / palm_scale
    return normalized.reshape(-1).astype(np.float32), palm_scale


def extract_features_from_hands(
    left_landmarks: Optional[np.ndarray],
    right_landmarks: Optional[np.ndarray],
) -> np.ndarray:
    """Build a 131-D float32 feature vector from optional left/right (21, 3) arrays.

    Layout:
        [0:63]    Normalized left hand landmarks (zeros if missing)
        [63:126]  Normalized right hand landmarks (zeros if missing)
        [126]     Left hand present flag (1.0 or 0.0)
        [127]     Right hand present flag (1.0 or 0.0)
        [128:131] Normalized inter-wrist delta (right_wrist - left_wrist) / mean_palm_scale
    """
    vec = np.zeros(config.FEATURE_DIM, dtype=np.float32)
    left_scale = 0.0
    right_scale = 0.0

    if left_landmarks is not None:
        left_vec, left_scale = _normalize_single_hand(left_landmarks)
        vec[: config.HAND_VEC_SIZE] = left_vec
        vec[126] = 1.0

    if right_landmarks is not None:
        right_vec, right_scale = _normalize_single_hand(right_landmarks)
        vec[config.HAND_VEC_SIZE : config.BOTH_HANDS_SIZE] = right_vec
        vec[127] = 1.0

    if left_landmarks is not None and right_landmarks is not None:
        mean_scale = max((left_scale + right_scale) * 0.5, 1e-5)
        left_wrist = np.asarray(left_landmarks, dtype=np.float32)[0]
        right_wrist = np.asarray(right_landmarks, dtype=np.float32)[0]
        delta = (right_wrist - left_wrist) / mean_scale
        # Clip extreme outliers for numerical stability
        vec[128:131] = np.clip(delta, -10.0, 10.0)

    return vec


@dataclass
class FrameDetection:
    """Result of running hand tracking on a single BGR frame."""

    features: Optional[np.ndarray]          # Shape (131,) or None if no hands detected
    hand_count: int                         # 0, 1, or 2 currently detected (after carry-over)
    raw_hand_count: int                     # Hands directly detected in this frame
    bbox: Optional[Tuple[int, int, int, int]]  # (x1, y1, x2, y2) covering detected hands
    annotated: np.ndarray                   # Frame copy with landmarks drawn


class HandTracker:
    """Wrapper around MediaPipe Hands returning normalized 131-D feature vectors."""

    def __init__(
        self,
        max_num_hands: int = config.MAX_NUM_HANDS,
        min_detection_confidence: float = config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = config.MIN_TRACKING_CONFIDENCE,
        carryover_frames: int = config.HAND_CARRYOVER_FRAMES,
        static_image_mode: bool = False,
    ) -> None:
        if mp is None or not hasattr(mp, "solutions"):
            raise RuntimeError(
                "MediaPipe Hands (mp.solutions.hands) is not available. "
                "Install a compatible version such as mediapipe>=0.10.9,<0.10.22."
            ) from _MP_IMPORT_ERROR

        self._mp_hands = mp.solutions.hands
        self._mp_draw = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._carryover_frames = carryover_frames
        self._last_left: Optional[np.ndarray] = None
        self._last_right: Optional[np.ndarray] = None
        self._left_missing = 0
        self._right_missing = 0

    def reset_carryover(self) -> None:
        self._last_left = None
        self._last_right = None
        self._left_missing = 0
        self._right_missing = 0

    def process(self, bgr_frame: np.ndarray, draw: bool = True) -> FrameDetection:
        """Detect up to two hands in a mirrored BGR frame and extract 131-D features."""
        h, w = bgr_frame.shape[:2]
        annotated = bgr_frame.copy() if draw else bgr_frame

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        left_lms: Optional[np.ndarray] = None
        right_lms: Optional[np.ndarray] = None
        xs, ys = [], []
        raw_count = 0

        if results.multi_hand_landmarks and results.multi_handedness:
            raw_count = len(results.multi_hand_landmarks)
            unassigned = []
            for hand_lms, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                coords = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark], dtype=np.float32
                )
                label = handedness.classification[0].label  # "Left" or "Right"
                if label == "Left" and left_lms is None:
                    left_lms = coords
                elif label == "Right" and right_lms is None:
                    right_lms = coords
                else:
                    unassigned.append(coords)

                for lm in hand_lms.landmark:
                    xs.append(int(lm.x * w))
                    ys.append(int(lm.y * h))

                if draw:
                    self._mp_draw.draw_landmarks(
                        annotated,
                        hand_lms,
                        self._mp_hands.HAND_CONNECTIONS,
                        self._mp_styles.get_default_hand_landmarks_style(),
                        self._mp_styles.get_default_hand_connections_style(),
                    )

            # Fallback if MediaPipe assigns duplicate handedness labels to two hands
            for coords in unassigned:
                if left_lms is None:
                    left_lms = coords
                elif right_lms is None:
                    right_lms = coords

        # Short carry-over only when at least one hand is currently visible
        # (prevents stale ghost hands when the user leaves the frame)
        if raw_count > 0:
            if left_lms is not None:
                self._last_left = left_lms
                self._left_missing = 0
            elif self._last_left is not None and self._left_missing < self._carryover_frames:
                left_lms = self._last_left
                self._left_missing += 1
            else:
                self._last_left = None

            if right_lms is not None:
                self._last_right = right_lms
                self._right_missing = 0
            elif self._last_right is not None and self._right_missing < self._carryover_frames:
                right_lms = self._last_right
                self._right_missing += 1
            else:
                self._last_right = None
        else:
            self.reset_carryover()

        hand_count = int(left_lms is not None) + int(right_lms is not None)
        features = (
            extract_features_from_hands(left_lms, right_lms) if hand_count > 0 else None
        )

        bbox: Optional[Tuple[int, int, int, int]] = None
        if xs and ys:
            pad = 16
            bbox = (
                max(0, min(xs) - pad),
                max(0, min(ys) - pad),
                min(w - 1, max(xs) + pad),
                min(h - 1, max(ys) + pad),
            )

        return FrameDetection(
            features=features,
            hand_count=hand_count,
            raw_hand_count=raw_count,
            bbox=bbox,
            annotated=annotated,
        )

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
