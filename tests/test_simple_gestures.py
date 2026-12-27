"""Tests for the 19 easy geometric word gestures incl. animated COME_HERE."""

from __future__ import annotations

import numpy as np
import pytest

from src.i18n import SUPPORTED_LANGUAGES, WORD_TRANSLATIONS, translate_sign
from src.simple_gestures import SIMPLE_WORD_LABELS, SimpleWordTracker, classify_simple_word


def _build_synthetic_hand(
    thumb_mode: str = "curled",  # "out", "up", "down", "curled", "ok", "still"
    index: bool = False,
    middle: bool = False,
    ring: bool = False,
    pinky: bool = False,
    curl_frac: float | None = None,  # 0.0 = fully curled, 1.0 = fully open
    offset_x: float = 0.5,
    offset_y: float = 0.65,
    scale: float = 0.14,
) -> list[list[float]]:
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = [0.0, 0.0]

    def _set_finger(mcp_i: int, mx: float, my: float, ext: bool, spread_x: float = 0.0):
        pts[mcp_i] = [mx, my]
        if curl_frac is not None:
            t = float(curl_frac)
            pts[mcp_i + 1] = [mx + spread_x * 0.4 * t, my - 0.22 - 0.16 * t]
            pts[mcp_i + 2] = [mx + spread_x * 0.7 * t, my + 0.05 - 0.77 * t]
            pts[mcp_i + 3] = [mx + spread_x * 1.0 * t, my + 0.24 - 1.29 * t]
        elif ext:
            pts[mcp_i + 1] = [mx + spread_x * 0.4, my - 0.38]
            pts[mcp_i + 2] = [mx + spread_x * 0.7, my - 0.72]
            pts[mcp_i + 3] = [mx + spread_x * 1.0, my - 1.05]
        else:
            pts[mcp_i + 1] = [mx, my - 0.22]
            pts[mcp_i + 2] = [mx, my + 0.05]
            pts[mcp_i + 3] = [mx, my + 0.24]

    _set_finger(5, -0.35, -0.95, index, spread_x=-0.16)
    _set_finger(9, -0.05, -1.00, middle, spread_x=-0.02)
    _set_finger(13, 0.22, -0.95, ring, spread_x=0.10)
    _set_finger(17, 0.45, -0.82, pinky, spread_x=0.22)

    if thumb_mode == "out":
        pts[1] = [-0.42, -0.25]
        pts[2] = [-0.68, -0.55]
        pts[3] = [-0.95, -0.78]
        pts[4] = [-1.18, -0.98]
    elif thumb_mode == "up":
        pts[1] = [-0.30, -0.30]
        pts[2] = [-0.48, -0.68]
        pts[3] = [-0.52, -1.12]
        pts[4] = [-0.54, -1.52]
    elif thumb_mode == "down":
        pts[1] = [-0.30, 0.15]
        pts[2] = [-0.48, 0.50]
        pts[3] = [-0.52, 0.95]
        pts[4] = [-0.54, 1.35]
    elif thumb_mode == "ok":
        pts[6] = [-0.42, -1.25]
        pts[7] = [-0.52, -1.08]
        pts[8] = [-0.58, -0.92]
        pts[1] = [-0.35, -0.25]
        pts[2] = [-0.50, -0.52]
        pts[3] = [-0.56, -0.74]
        pts[4] = [-0.60, -0.90]
    else:  # curled / still
        pts[1] = [-0.30, -0.25]
        pts[2] = [-0.30, -0.52]
        pts[3] = [-0.15, -0.68]
        pts[4] = [0.05, -0.72]

    pts[:, 0] = pts[:, 0] * scale * 0.75 + offset_x
    pts[:, 1] = pts[:, 1] * scale + offset_y
    return pts.tolist()


def _roof_hands():
    left = np.array(_build_synthetic_hand("out", True, True, True, True, offset_x=0.38, offset_y=0.68))
    right = np.array(_build_synthetic_hand("out", True, True, True, True, offset_x=0.62, offset_y=0.68))
    # Tilt left hand top toward center & right hand top toward center (forming a roof ^)
    def _tilt(arr, ang_deg):
        c, s = np.cos(np.deg2rad(ang_deg)), np.sin(np.deg2rad(ang_deg))
        w = arr[0].copy()
        d = arr - w
        # Convert to isotropic, rotate, convert back
        x = d[:, 0] * (4.0 / 3.0)
        y = d[:, 1]
        xr = c * x - s * y
        yr = s * x + c * y
        out = np.stack([xr / (4.0 / 3.0), yr], axis=1) + w
        return out.tolist()

    return [_tilt(left, 36.0), _tilt(right, -36.0)]


CASES = [
    ("HELLO", [_build_synthetic_hand("out", True, True, True, True)]),
    ("THANK_YOU", [_build_synthetic_hand("curled", True, True, False, False)]),
    ("GOOD", [_build_synthetic_hand("up", False, False, False, False)]),
    ("BAD", [_build_synthetic_hand("down", False, False, False, False)]),
    ("OK", [_build_synthetic_hand("out", True, False, False, False)]),
    ("ALRIGHT", [_build_synthetic_hand("ok", False, True, True, True)]),
    ("PLEASE", [_build_synthetic_hand("curled", True, False, False, False)]),
    ("HELP", [_build_synthetic_hand("out", True, False, False, True)]),
    ("WATER", [_build_synthetic_hand("out", False, False, False, True)]),
    ("FOOD", [_build_synthetic_hand("curled", True, True, True, False)]),
    ("SORRY", [_build_synthetic_hand("curled", True, True, True, True)]),
    ("HAPPY", [_build_synthetic_hand("curled", True, False, False, True)]),
    ("YES", [_build_synthetic_hand("curled", False, False, False, True)]),
    ("STOP", [_build_synthetic_hand("curled", False, False, False, False)]),
    (
        "PLEASED",
        [
            _build_synthetic_hand("out", True, True, True, True, offset_x=0.44),
            _build_synthetic_hand("out", True, True, True, True, offset_x=0.56),
        ],
    ),
    (
        "NO",
        [
            _build_synthetic_hand("curled", False, False, False, False, offset_x=0.42),
            _build_synthetic_hand("curled", False, False, False, False, offset_x=0.58),
        ],
    ),
    (
        "WAIT",
        [
            _build_synthetic_hand("curled", True, True, False, False, offset_x=0.35),
            _build_synthetic_hand("curled", True, True, False, False, offset_x=0.65),
        ],
    ),
    ("HOME", _roof_hands()),
]


@pytest.mark.parametrize("expected,hands", CASES)
def test_easy_word_gesture_classified_correctly(expected, hands):
    probs = classify_simple_word(hands, aspect=4.0 / 3.0)
    assert probs is not None
    assert np.isclose(float(probs.sum()), 1.0, atol=1e-4)
    idx = int(np.argmax(probs))
    assert SIMPLE_WORD_LABELS[idx] == expected, f"Expected {expected}, got {SIMPLE_WORD_LABELS[idx]}"
    assert float(probs[idx]) >= 0.70


@pytest.mark.parametrize("expected,hands", CASES)
def test_easy_word_gesture_works_mirrored(expected, hands):
    mirrored = [[[1.0 - p[0], p[1]] for p in h] for h in hands]
    probs = classify_simple_word(mirrored, aspect=4.0 / 3.0)
    assert probs is not None
    assert SIMPLE_WORD_LABELS[int(np.argmax(probs))] == expected


def test_come_here_beckon_wave_detected():
    """4 fingers folding & unfolding while thumb stays still triggers COME_HERE."""
    tracker = SimpleWordTracker()
    curl_wave = [1.0, 0.8, 0.4, 0.05, 0.0, 0.25, 0.65, 1.0, 0.75, 0.25, 0.0, 0.45, 0.95]
    last_probs = None
    for f in curl_wave:
        hand = _build_synthetic_hand(thumb_mode="still", curl_frac=f)
        last_probs = tracker.update([hand], aspect=4.0 / 3.0)
    assert last_probs is not None
    idx = int(np.argmax(last_probs))
    assert SIMPLE_WORD_LABELS[idx] == "COME_HERE"
    assert float(last_probs[idx]) >= 0.75


def test_good_thumbs_up_does_not_collide_with_stop_bad_or_ok():
    hand = _build_synthetic_hand("up", False, False, False, False)
    probs = classify_simple_word([hand], aspect=4.0 / 3.0)
    assert probs is not None
    assert SIMPLE_WORD_LABELS[int(np.argmax(probs))] == "GOOD"
    assert float(np.max(probs)) >= 0.75


def test_home_and_pleased_never_collide():
    # Close vertical Namaste -> PLEASED
    namaste = [
        _build_synthetic_hand("out", True, True, True, True, offset_x=0.45),
        _build_synthetic_hand("out", True, True, True, True, offset_x=0.55),
    ]
    p1 = classify_simple_word(namaste, aspect=4.0 / 3.0)
    assert SIMPLE_WORD_LABELS[int(np.argmax(p1))] == "PLEASED"

    # Angled roof with wrists ~1.7x palm_scale apart (the exact range that collided before!)
    roof = _roof_hands()
    p2 = classify_simple_word(roof, aspect=4.0 / 3.0)
    assert SIMPLE_WORD_LABELS[int(np.argmax(p2))] == "HOME"

    # Tighter roof (wrists closer together, still angled ^)
    left = np.array(_build_synthetic_hand("out", True, True, True, True, offset_x=0.41, offset_y=0.68))
    right = np.array(_build_synthetic_hand("out", True, True, True, True, offset_x=0.59, offset_y=0.68))
    def _tilt(arr, ang_deg):
        c, s = np.cos(np.deg2rad(ang_deg)), np.sin(np.deg2rad(ang_deg))
        w = arr[0].copy()
        d = arr - w
        x, y = d[:, 0] * (4.0 / 3.0), d[:, 1]
        return (np.stack([(c * x - s * y) / (4.0 / 3.0), s * x + c * y], axis=1) + w).tolist()
    # Sharp acute-angle roof (~50° apex) -> HOME even with closer wrists!
    left_a = np.array(_build_synthetic_hand("out", True, True, True, True, offset_x=0.41, offset_y=0.68))
    right_a = np.array(_build_synthetic_hand("out", True, True, True, True, offset_x=0.59, offset_y=0.68))
    p_acute = classify_simple_word([_tilt(left_a, 25.0), _tilt(right_a, -25.0)], aspect=4.0 / 3.0)
    assert SIMPLE_WORD_LABELS[int(np.argmax(p_acute))] == "HOME"


def test_stop_and_bad_never_collide():
    stop_hand = _build_synthetic_hand("curled", False, False, False, False)
    ps = classify_simple_word([stop_hand], aspect=4.0 / 3.0)
    assert SIMPLE_WORD_LABELS[int(np.argmax(ps))] == "STOP"

    bad_hand = _build_synthetic_hand("down", False, False, False, False)
    pb = classify_simple_word([bad_hand], aspect=4.0 / 3.0)
    assert SIMPLE_WORD_LABELS[int(np.argmax(pb))] == "BAD"

    # Tilted fist pointing downward with tucked thumb must NOT falsely trigger STOP
    bad_arr = np.array(_build_synthetic_hand("down", False, False, False, False))
    w = bad_arr[0].copy()
    d = bad_arr - w
    c, s = np.cos(np.deg2rad(20.0)), np.sin(np.deg2rad(20.0))
    x, y = d[:, 0] * (4.0 / 3.0), d[:, 1]
    bad_tilted = (np.stack([(c * x - s * y) / (4.0 / 3.0), s * x + c * y], axis=1) + w).tolist()
    pbt = classify_simple_word([bad_tilted], aspect=4.0 / 3.0)
    assert SIMPLE_WORD_LABELS[int(np.argmax(pbt))] == "BAD"


def test_all_18_easy_words_translate_in_all_6_languages():
    for word in SIMPLE_WORD_LABELS:
        for lang in SUPPORTED_LANGUAGES:
            assert word in WORD_TRANSLATIONS[lang], f"Missing {lang} translation for {word}"
            assert len(translate_sign(word, lang).strip()) > 0
