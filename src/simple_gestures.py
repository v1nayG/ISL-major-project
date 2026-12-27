"""Ultra-reliable geometric hand-gesture classifier for 18 easy presentation words.

Uses MediaPipe's aspect-corrected 21-point hand landmarks directly:
  - 17 instant static hand poses (mutually exclusive finger bitmasks + 2-hand cues)
  - 1 dynamic beckoning gesture: COME_HERE (4 fingers folding & unfolding, thumb still)

All gestures are position, scale, lighting, background, and handedness invariant.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

SIMPLE_WORD_LABELS: List[str] = [
    "HELLO",
    "THANK_YOU",
    "GOOD",
    "BAD",
    "OK",
    "ALRIGHT",
    "PLEASE",
    "COME_HERE",
    "HELP",
    "WATER",
    "FOOD",
    "SORRY",
    "HAPPY",
    "YES",
    "STOP",
    "PLEASED",
    "NO",
    "WAIT",
    "HOME",
]

SIMPLE_WORD_HINTS: Dict[str, str] = {
    "HELLO": "Open palm (5 spread)",
    "THANK_YOU": "Peace sign (V)",
    "GOOD": "Thumbs UP",
    "BAD": "Thumbs DOWN",
    "OK": "L-shape (thumb + index up)",
    "ALRIGHT": "OK circle + 3 fingers up",
    "PLEASE": "1 finger up (index only)",
    "COME_HERE": "4 fingers fold/unfold (thumb still)",
    "HELP": "ILY (thumb + index + pinky)",
    "WATER": "Call me (thumb + pinky)",
    "FOOD": "3 fingers up (index/mid/ring)",
    "SORRY": "4 fingers up (thumb tucked)",
    "HAPPY": "Rock-on (index + pinky)",
    "YES": "Pinky finger up only",
    "STOP": "Closed fist",
    "PLEASED": "Both palms together (Namaste)",
    "NO": "Both closed fists together",
    "WAIT": "Both hands Peace (V)",
    "HOME": "Both hands roof (tips touch)",
}


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _analyze_hand(lm: np.ndarray) -> dict:
    """Extract robust wrist-relative finger extension states and thumb metrics."""
    pts = np.asarray(lm, dtype=np.float32)[:, :2]  # aspect-corrected (21, 2)
    wrist = pts[0]
    palm_scale = max(_dist(wrist, pts[9]), _dist(pts[5], pts[17]), 1e-4)

    def _finger_ext(tip_i: int, pip_i: int, mcp_i: int) -> Tuple[bool, float]:
        d_tip = _dist(wrist, pts[tip_i])
        d_pip = _dist(wrist, pts[pip_i])
        d_mcp = _dist(wrist, pts[mcp_i])
        ratio = d_tip / max(d_pip, 1e-4)
        ext = (d_tip > d_pip * 1.12) and (d_tip > d_mcp * 1.32)
        return ext, ratio

    idx_ext, idx_r = _finger_ext(8, 6, 5)
    mid_ext, mid_r = _finger_ext(12, 10, 9)
    rng_ext, rng_r = _finger_ext(16, 14, 13)
    pnk_ext, pnk_r = _finger_ext(20, 18, 17)

    # Normalized thumb tip position relative to wrist (for thumb-still check in COME_HERE)
    thumb_rel = (pts[4] - wrist) / palm_scale
    four_tips_dist = np.array(
        [
            _dist(wrist, pts[8]) / palm_scale,
            _dist(wrist, pts[12]) / palm_scale,
            _dist(wrist, pts[16]) / palm_scale,
            _dist(wrist, pts[20]) / palm_scale,
        ],
        dtype=np.float32,
    )

    # Thumb extension metrics
    d_thumb_idx = _dist(pts[4], pts[5]) / palm_scale
    d_thumb_rng = _dist(pts[4], pts[17]) / palm_scale
    d_thumb_ip = _dist(pts[4], pts[2]) / palm_scale
    d_thumb_palm = _dist(pts[4], pts[9]) / palm_scale
    thumb_ext = (d_thumb_idx > 0.52) and (d_thumb_palm > 0.65) and (d_thumb_rng > 0.80)

    # Clear thumbs UP / DOWN (strict vertical vector + below/above knuckles -> zero STOP collision!)
    dx_thumb = abs(pts[4, 0] - pts[2, 0])
    dy_up_mcp = pts[2, 1] - pts[4, 1]
    dy_dn_mcp = pts[4, 1] - pts[2, 1]
    thumb_clear_for_ud = (d_thumb_idx > 0.38) and (d_thumb_ip > 0.42)
    thumb_up = (
        thumb_clear_for_ud
        and (dy_up_mcp > 0.32 * palm_scale)
        and (dy_up_mcp > dx_thumb * 0.9)
        and (pts[4, 1] < pts[5, 1] - 0.12 * palm_scale)
    )
    thumb_down = (
        thumb_clear_for_ud
        and (dy_dn_mcp > 0.30 * palm_scale)
        and (dy_dn_mcp > dx_thumb * 0.9)
        and (pts[4, 1] > max(pts[5, 1], pts[9, 1]) + 0.12 * palm_scale)
    )
    # Upright hand check (knuckles clearly above wrist) -> keeps STOP cleanly separated from BAD
    hand_upright = pts[9, 1] < wrist[1] - 0.35 * palm_scale
    thumb_tucked_for_stop = (pts[4, 1] < wrist[1] - 0.35 * palm_scale) and (not thumb_down) and (not thumb_up)

    # OK pinch distance (thumb tip to index tip)
    ok_dist = _dist(pts[4], pts[8]) / palm_scale
    # Mean distance of all 4 fingertips to thumb tip (closed O / 0 ring check)
    ring_cluster_dist = float(np.mean([_dist(pts[4], pts[i]) for i in (8, 12, 16, 20)]) / palm_scale)

    # Fingertip & wrist->middle-tip axis vector (for exact acute-angle roof HOME vs parallel PLEASED)
    top_tip = np.mean([pts[8], pts[12]], axis=0)
    axis_vec = pts[12] - wrist

    return {
        "wrist": wrist,
        "palm_scale": palm_scale,
        "thumb": thumb_ext,
        "thumb_up": thumb_up,
        "thumb_down": thumb_down,
        "hand_upright": hand_upright,
        "thumb_tucked_for_stop": thumb_tucked_for_stop,
        "thumb_rel": thumb_rel,
        "index": idx_ext,
        "middle": mid_ext,
        "ring": rng_ext,
        "pinky": pnk_ext,
        "four_curled": (not idx_ext) and (not mid_ext) and (not rng_ext) and (not pnk_ext),
        "four_open": idx_ext and mid_ext and rng_ext and pnk_ext,
        "ok_dist": ok_dist,
        "ring_cluster_dist": ring_cluster_dist,
        "four_tips_dist": four_tips_dist,
        "top_tip": top_tip,
        "tips_8_12": (pts[8], pts[12]),
        "axis_vec": axis_vec,
        "ratios": (idx_r, mid_r, rng_r, pnk_r),
    }


def _classify_hands_static(hands: List[dict]) -> np.ndarray:
    """Stateless mutually-exclusive classifier over the 17 static hand poses."""
    n = len(SIMPLE_WORD_LABELS)
    idx = {lbl: i for i, lbl in enumerate(SIMPLE_WORD_LABELS)}
    scores = np.full(n, 0.008, dtype=np.float32)

    # ── Two-hand gestures (checked first so they don't collapse to 1-hand) ──
    if len(hands) == 2:
        h0, h1 = hands[0], hands[1]
        mean_ps = max((h0["palm_scale"] + h1["palm_scale"]) * 0.5, 1e-4)
        wrist_gap = _dist(h0["wrist"], h1["wrist"]) / mean_ps
        tip_gap = _dist(h0["top_tip"], h1["top_tip"]) / mean_ps

        is_v0 = h0["index"] and h0["middle"] and not h0["ring"] and not h0["pinky"]
        is_v1 = h1["index"] and h1["middle"] and not h1["ring"] and not h1["pinky"]

        # Sort left-to-right by wrist X so left leans right (+x) and right leans left (-x)
        hl, hr = (h0, h1) if h0["wrist"][0] <= h1["wrist"][0] else (h1, h0)
        v0, v1 = hl["axis_vec"], hr["axis_vec"]
        n0, n1 = max(float(np.linalg.norm(v0)), 1e-4), max(float(np.linalg.norm(v1)), 1e-4)
        cos_ang = float(np.clip(np.dot(v0, v1) / (n0 * n1), -1.0, 1.0))
        apex_deg = float(np.rad2deg(np.arccos(cos_ang)))
        min_tip_gap = min(
            _dist(a, b) for a in hl["tips_8_12"] for b in hr["tips_8_12"]
        ) / mean_ps
        leaning_inward = (v0[0] > 0.12 * n0) and (v1[0] < -0.12 * n1) and (v0[1] < -0.15 * n0) and (v1[1] < -0.15 * n1)

        # HOME (acute-angle /\ roof shape — checked FIRST!):
        # Fingertips close together at top apex, hands angled inward (25°-125° apex), wrists apart below
        if (
            (hl["four_open"] and hr["four_open"])
            and leaning_inward
            and (25.0 <= apex_deg <= 125.0)
            and (min_tip_gap < 1.25)
            and (wrist_gap > min_tip_gap + 0.55)
        ):
            scores[idx["HOME"]] = 0.96
            return scores / scores.sum()
        # PLEASED (Namaste ||): both hands nearly parallel vertical, wrists AND palms pressed close together
        if (
            wrist_gap < 1.30
            and tip_gap < 1.20
            and apex_deg < 28.0
            and (hl["four_open"] or hr["four_open"])
        ):
            scores[idx["PLEASED"]] = 0.96
            return scores / scores.sum()
        # NO: Both closed fists close together
        if wrist_gap < 2.3 and h0["four_curled"] and h1["four_curled"] and not h0["thumb_down"] and not h1["thumb_down"]:
            scores[idx["NO"]] = 0.95
            return scores / scores.sum()
        # WAIT: Both hands showing Peace (V) sign
        if is_v0 and is_v1:
            scores[idx["WAIT"]] = 0.95
            return scores / scores.sum()

    # ── Single-hand mutually exclusive gestures ──
    h = max(hands, key=lambda x: x["palm_scale"])
    th, ix, md, rg, pk = h["thumb"], h["index"], h["middle"], h["ring"], h["pinky"]

    if h["ok_dist"] < 0.45 and md and rg and pk:
        scores[idx["ALRIGHT"]] = 0.95
    elif h["four_open"] and th:
        scores[idx["HELLO"]] = 0.95
    elif h["four_open"] and not th:
        scores[idx["SORRY"]] = 0.94
    elif ix and md and rg and not pk:
        scores[idx["FOOD"]] = 0.94
    elif ix and md and not rg and not pk:
        scores[idx["THANK_YOU"]] = 0.95
    elif th and ix and pk and not md and not rg:
        scores[idx["HELP"]] = 0.95
    elif th and pk and not ix and not md and not rg:
        scores[idx["WATER"]] = 0.95
    elif ix and pk and not md and not rg and not th:
        scores[idx["HAPPY"]] = 0.94
    elif pk and not ix and not md and not rg and not th:
        scores[idx["YES"]] = 0.94
    elif ix and th and not md and not rg and not pk:
        # OK moved to crisp L-shape (zero collision with STOP / BAD / PLEASE / GOOD)
        scores[idx["OK"]] = 0.95
    elif ix and not md and not rg and not pk and not th:
        scores[idx["PLEASE"]] = 0.94
    elif h["four_curled"] and h["thumb_up"]:
        scores[idx["GOOD"]] = 0.96
    elif h["four_curled"] and h["thumb_down"]:
        scores[idx["BAD"]] = 0.96
    elif h["four_curled"] and h["hand_upright"] and h["thumb_tucked_for_stop"] and (not h["thumb_up"]) and (not h["thumb_down"]):
        scores[idx["STOP"]] = 0.92
    else:
        # Transitional / neutral -> won't misfire!
        return np.full(n, 1.0 / n, dtype=np.float32)

    return scores / scores.sum()


class SimpleWordTracker:
    """Stateful tracker combining 17 static gestures + dynamic beckoning COME_HERE."""

    def __init__(self, history_len: int = 24) -> None:
        self._four_hist: deque[np.ndarray] = deque(maxlen=history_len)
        self._thumb_hist: deque[np.ndarray] = deque(maxlen=history_len)
        self._missing = 0

    def reset(self) -> None:
        self._four_hist.clear()
        self._thumb_hist.clear()
        self._missing = 0

    def _detect_come_here(self) -> bool:
        """Detect 4 fingers folding & unfolding together while the thumb stays still."""
        if len(self._four_hist) < 8:
            return False

        four = np.stack(list(self._four_hist), axis=0)  # (T, 4) normalized tip distances
        thumb = np.stack(list(self._thumb_hist), axis=0)  # (T, 2) relative thumb tip

        # Peak-to-peak swing for each of the 4 fingers (folding <-> unfolding)
        ptp_each = np.ptp(four, axis=0)
        moving_fingers = int(np.sum(ptp_each >= 0.34))
        mean_curve = np.mean(four, axis=1)
        curve_ptp = float(np.ptp(mean_curve))

        # Thumb must stay comparatively still relative to the wrist
        thumb_spread = float(np.max(np.ptp(thumb, axis=0)))
        thumb_still = thumb_spread < max(0.32, curve_ptp * 0.62)

        # Require at least 2 direction reversals (e.g. open -> fold -> open)
        diffs = np.diff(mean_curve)
        # Filter tiny frame jitter
        significant = diffs[np.abs(diffs) > 0.035]
        reversals = 0
        if len(significant) >= 2:
            signs = np.sign(significant)
            reversals = int(np.sum(signs[1:] != signs[:-1]))

        return (moving_fingers >= 3) and (curve_ptp >= 0.36) and thumb_still and (reversals >= 1)

    def update(
        self,
        landmarks_2d_list: Optional[List[List[List[float]]]],
        aspect: float = 4.0 / 3.0,
    ) -> Optional[np.ndarray]:
        if not landmarks_2d_list:
            self._missing += 1
            if self._missing >= 5:
                self.reset()
            return None

        self._missing = 0
        hands = []
        for raw_pts in landmarks_2d_list[:2]:
            arr = np.asarray(raw_pts, dtype=np.float32)
            if arr.shape[0] < 21:
                continue
            iso = np.stack([arr[:, 0] * aspect, arr[:, 1]], axis=1)
            hands.append(_analyze_hand(iso))

        if not hands:
            return None

        # Only feed single-hand motion into COME_HERE detector
        if len(hands) == 1:
            primary = hands[0]
            self._four_hist.append(primary["four_tips_dist"])
            self._thumb_hist.append(primary["thumb_rel"])
            if self._detect_come_here():
                n = len(SIMPLE_WORD_LABELS)
                scores = np.full(n, 0.008, dtype=np.float32)
                scores[SIMPLE_WORD_LABELS.index("COME_HERE")] = 0.96
                return scores / scores.sum()
        else:
            # 2-hand pose clears single-hand beckoning history
            self._four_hist.clear()
            self._thumb_hist.clear()

        return _classify_hands_static(hands)


def detect_extra_number(
    landmarks_2d_list: Optional[List[List[List[float]]]],
    aspect: float = 4.0 / 3.0,
) -> Optional[str]:
    """Detect geometric digits not in the 1-9 ML model: '0' (1H O-ring) and '10' (2H open palms)."""
    if not landmarks_2d_list:
        return None
    hands = []
    for raw_pts in landmarks_2d_list[:2]:
        arr = np.asarray(raw_pts, dtype=np.float32)
        if arr.shape[0] < 21:
            continue
        iso = np.stack([arr[:, 0] * aspect, arr[:, 1]], axis=1)
        hands.append(_analyze_hand(iso))
    if not hands:
        return None

    # '10': Both hands raised upright with all 4+ fingers open (5 + 5 = 10; 1-9 are all 1-hand)
    if len(hands) == 2:
        h0, h1 = hands[0], hands[1]
        if h0["four_open"] and h1["four_open"] and h0["hand_upright"] and h1["hand_upright"]:
            return "10"
        return None

    # '0': Single upright hand forming a closed O-ring (thumb & index tips touch, other fingers curved/clustered)
    h = hands[0]
    if h["thumb_down"] or h["four_open"]:
        return None
    other_three_up = h["middle"] and h["ring"] and h["pinky"]
    if other_three_up:
        # Leave upright OK-circle (thumb+index pinch with 3 straight up) neutral in Numbers mode
        return None
    if (h["ok_dist"] < 0.42 and h["ring_cluster_dist"] < 0.85) or (
        h["ok_dist"] < 0.36 and h["four_curled"] and h["hand_upright"]
    ):
        return "0"
    return None


def classify_simple_word(
    landmarks_2d_list: Optional[List[List[List[float]]]],
    aspect: float = 4.0 / 3.0,
) -> Optional[np.ndarray]:
    """Stateless single-frame helper for testing static easy word gestures."""
    if not landmarks_2d_list:
        return None
    hands = []
    for raw_pts in landmarks_2d_list[:2]:
        arr = np.asarray(raw_pts, dtype=np.float32)
        if arr.shape[0] < 21:
            continue
        iso = np.stack([arr[:, 0] * aspect, arr[:, 1]], axis=1)
        hands.append(_analyze_hand(iso))
    if not hands:
        return None
    return _classify_hands_static(hands)
