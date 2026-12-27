"""Hand tracking and canonical, handedness-free 131-D feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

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
    """Build a canonical, handedness-free 131-D float32 feature vector.

    Rules (eliminates MediaPipe Left/Right flip bugs):
        - If 1 hand is present (in either argument), always place it in slot 0 [0:63].
        - If 2 hands are present, sort them left-to-right by wrist X coordinate.

    Layout:
        [0:63]    Normalized hand 0 landmarks (single hand or leftmost hand)
        [63:126]  Normalized hand 1 landmarks (rightmost hand, or zeros if 1 hand)
        [126]     Hand 0 present flag (1.0 or 0.0)
        [127]     Hand 1 present flag (1.0 or 0.0)
        [128:131] Normalized inter-wrist delta (hand1_wrist - hand0_wrist) / mean_palm_scale
    """
    hands: List[np.ndarray] = []
    if left_landmarks is not None:
        hands.append(np.asarray(left_landmarks, dtype=np.float32))
    if right_landmarks is not None:
        hands.append(np.asarray(right_landmarks, dtype=np.float32))

    vec = np.zeros(config.FEATURE_DIM, dtype=np.float32)
    if not hands:
        return vec

    if len(hands) == 2 and hands[1][0, 0] < hands[0][0, 0]:
        hands[0], hands[1] = hands[1], hands[0]

    vec0, scale0 = _normalize_single_hand(hands[0])
    vec[: config.HAND_VEC_SIZE] = vec0
    vec[126] = 1.0

    if len(hands) == 2:
        vec1, scale1 = _normalize_single_hand(hands[1])
        vec[config.HAND_VEC_SIZE : config.BOTH_HANDS_SIZE] = vec1
        vec[127] = 1.0
        mean_scale = max((scale0 + scale1) * 0.5, 1e-5)
        delta = (hands[1][0] - hands[0][0]) / mean_scale
        vec[128:131] = np.clip(delta, -10.0, 10.0)

    return vec


def canonicalize_vector(vec: np.ndarray) -> np.ndarray:
    """Convert an older Left/Right-slotted 131-D vector to canonical X-sorted layout."""
    out = np.asarray(vec, dtype=np.float32).copy()
    lp = out[126] > 0.5
    rp = out[127] > 0.5

    if not lp and rp:
        out[:63] = out[63:126].copy()
        out[63:126] = 0.0
        out[126] = 1.0
        out[127] = 0.0
        out[128:131] = 0.0
    elif lp and rp and out[128] < 0.0:
        lc = out[:63].copy()
        rc = out[63:126].copy()
        out[:63] = rc
        out[63:126] = lc
        out[128:131] = -out[128:131]
    return out


@dataclass
class FrameDetection:
    """Result of running hand tracking on a single BGR frame."""

    features: Optional[np.ndarray]             # Shape (131,) or None if no hands detected
    hand_count: int                            # 0, 1, or 2 currently detected (after carry-over)
    raw_hand_count: int                        # Hands directly detected in this frame
    bbox: Optional[Tuple[int, int, int, int]]  # (x1, y1, x2, y2) covering detected hands
    annotated: np.ndarray                      # Frame copy with landmarks drawn
    landmarks_2d: Optional[List[List[List[float]]]] = None  # Normalized (x, y) 21-pt skeletons for UI overlay


class HandTracker:
    """Wrapper around MediaPipe Hands returning aspect-corrected, canonical 131-D vectors."""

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
        self._last_hands: List[np.ndarray] = []
        self._missing_second = 0

    def reset_carryover(self) -> None:
        self._last_hands = []
        self._missing_second = 0

    def process(self, bgr_frame: np.ndarray, draw: bool = True) -> FrameDetection:
        """Detect up to two hands in a BGR frame and extract canonical 131-D features."""
        h, w = bgr_frame.shape[:2]
        aspect = float(w) / max(float(h), 1.0)
        annotated = bgr_frame.copy() if draw else bgr_frame

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        detected_hands: List[np.ndarray] = []
        landmarks_2d: List[List[List[float]]] = []
        xs, ys = [], []
        raw_count = 0

        if results.multi_hand_landmarks:
            raw_count = len(results.multi_hand_landmarks)
            for hand_lms in results.multi_hand_landmarks[:2]:
                # Convert to square aspect-corrected coordinates so 4:3, 16:9 & 1:1 match
                coords = np.array(
                    [[lm.x * aspect, lm.y, lm.z * aspect] for lm in hand_lms.landmark],
                    dtype=np.float32,
                )
                detected_hands.append(coords)
                landmarks_2d.append(
                    [[round(float(lm.x), 4), round(float(lm.y), 4)] for lm in hand_lms.landmark]
                )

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

        # Keep hands sorted left-to-right by wrist X
        detected_hands.sort(key=lambda pts: float(pts[0, 0]))

        # Short carry-over if the 2nd hand briefly disappears during overlap
        if raw_count == 2:
            self._last_hands = [h_arr.copy() for h_arr in detected_hands]
            self._missing_second = 0
        elif raw_count == 1:
            if len(self._last_hands) == 2 and self._missing_second < self._carryover_frames:
                cur_x = float(detected_hands[0][0, 0])
                d0 = abs(cur_x - float(self._last_hands[0][0, 0]))
                d1 = abs(cur_x - float(self._last_hands[1][0, 0]))
                other = self._last_hands[1] if d0 <= d1 else self._last_hands[0]
                detected_hands.append(other)
                detected_hands.sort(key=lambda pts: float(pts[0, 0]))
                self._missing_second += 1
            else:
                self._last_hands = [detected_hands[0].copy()]
                self._missing_second = 0
        else:
            self.reset_carryover()

        hand_count = len(detected_hands)
        if hand_count == 2:
            features = extract_features_from_hands(detected_hands[0], detected_hands[1])
        elif hand_count == 1:
            features = extract_features_from_hands(detected_hands[0], None)
        else:
            features = None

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
            landmarks_2d=landmarks_2d,
        )

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
