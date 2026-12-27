"""Tests for separate Letters and Numbers mode filtering in the backend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from server import _filter_static_probs, _is_digit_label


def test_is_digit_label():
    for d in ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"]:
        assert _is_digit_label(d) is True
    for ch in ["A", "B", "Z", "अ", "क्ष", "HELLO"]:
        assert _is_digit_label(ch) is False


def test_filter_static_probs_separates_letters_and_numbers():
    labels = ["1", "2", "3", "A", "V", "W"]
    # Simulate ambiguous sign where "V" (0.50) and "2" (0.40) compete
    raw = np.array([0.02, 0.40, 0.03, 0.02, 0.50, 0.03], dtype=np.float32)

    l_probs, l_labels = _filter_static_probs(raw, labels, "letters")
    assert l_labels == ["A", "V", "W"]
    assert np.isclose(np.sum(l_probs), 1.0, atol=1e-5)
    assert l_labels[int(np.argmax(l_probs))] == "V"
    assert l_probs[1] == pytest.approx(0.50 / 0.55, rel=1e-4)

    n_probs, n_labels = _filter_static_probs(raw, labels, "numbers")
    assert n_labels == ["1", "2", "3"]
    assert np.isclose(np.sum(n_probs), 1.0, atol=1e-5)
    assert n_labels[int(np.argmax(n_probs))] == "2"
    assert n_probs[1] == pytest.approx(0.40 / 0.45, rel=1e-4)


def test_filter_static_probs_zero_mass_is_safe():
    labels = ["1", "2", "A", "B"]
    raw = np.array([0.0, 0.0, 0.6, 0.4], dtype=np.float32)

    n_probs, n_labels = _filter_static_probs(raw, labels, "numbers")
    assert n_labels == ["1", "2"]
    assert np.all(n_probs == 0.0)
    assert not np.any(np.isnan(n_probs))


def test_marathi_and_asl_labels_have_no_numbers():
    root = Path(__file__).resolve().parent.parent
    for rel in ["models/asl/static_labels.json", "models/marathi/static_labels.json"]:
        labels = json.loads((root / rel).read_text(encoding="utf-8"))
        probs = np.full(len(labels), 1.0 / len(labels), dtype=np.float32)

        l_probs, l_labels = _filter_static_probs(probs, labels, "letters")
        n_probs, n_labels = _filter_static_probs(probs, labels, "numbers")

        assert len(l_labels) == len(labels)
        assert np.isclose(np.sum(l_probs), 1.0, atol=1e-5)
        assert n_labels == []
        assert n_probs.size == 0


def test_isl_static_labels_split_into_26_letters_and_9_numbers():
    root = Path(__file__).resolve().parent.parent
    labels = json.loads((root / "models/static_labels.json").read_text(encoding="utf-8"))
    probs = np.full(len(labels), 1.0 / len(labels), dtype=np.float32)

    _, l_labels = _filter_static_probs(probs, labels, "letters")
    _, n_labels = _filter_static_probs(probs, labels, "numbers")

    assert len(l_labels) == 26
    assert len(n_labels) == 9
    assert n_labels == [str(i) for i in range(1, 10)]


def _synth_open_hand(cx: float = 0.5, cy: float = 0.7) -> list[list[float]]:
    pts = [
        [0.0, 0.0],
        [-0.08, -0.05], [-0.14, -0.10], [-0.19, -0.15], [-0.24, -0.20],
        [-0.09, -0.18], [-0.11, -0.27], [-0.12, -0.34], [-0.13, -0.40],
        [-0.02, -0.20], [-0.02, -0.30], [-0.02, -0.38], [-0.02, -0.44],
        [0.05, -0.18], [0.06, -0.27], [0.07, -0.35], [0.08, -0.41],
        [0.12, -0.14], [0.14, -0.21], [0.16, -0.27], [0.18, -0.33],
    ]
    return [[cx + x, cy + y] for x, y in pts]


def _synth_o_ring_hand(cx: float = 0.5, cy: float = 0.75) -> list[list[float]]:
    pts = [
        [0.0, 0.0],
        [-0.08, -0.06], [-0.13, -0.13], [-0.12, -0.22], [-0.05, -0.28],
        [-0.03, -0.20], [-0.03, -0.31], [-0.04, -0.36], [-0.05, -0.29],
        [0.03, -0.20], [0.05, -0.30], [0.01, -0.34], [-0.03, -0.28],
        [0.09, -0.18], [0.10, -0.27], [0.05, -0.31], [-0.01, -0.26],
        [0.14, -0.15], [0.15, -0.23], [0.09, -0.27], [0.02, -0.24],
    ]
    return [[cx + x, cy + y] for x, y in pts]


def test_extra_numbers_0_and_10_detected_without_collisions():
    from src.simple_gestures import detect_extra_number

    # '0' (1-hand closed O-ring)
    o_hand = _synth_o_ring_hand()
    assert detect_extra_number([o_hand]) == "0"
    o_mirrored = [[1.0 - x, y] for x, y in o_hand]
    assert detect_extra_number([o_mirrored]) == "0"

    # '10' (2 open palms up)
    left_open = _synth_open_hand(cx=0.30, cy=0.72)
    right_open = _synth_open_hand(cx=0.70, cy=0.72)
    assert detect_extra_number([left_open, right_open]) == "10"

    # Single open palm ('5') must NOT trigger '10' or '0'
    assert detect_extra_number([left_open]) is None

    # OK-circle (thumb+index touching, 3 fingers straight up) must NOT trigger '0'
    ok_hand = _synth_open_hand()
    ok_hand[4] = [ok_hand[8][0], ok_hand[8][1]]
    # Slightly pull index tip inward to meet thumb
    ok_hand[8] = [0.46, 0.44]
    ok_hand[4] = [0.46, 0.44]
    assert detect_extra_number([ok_hand]) is None


def test_0_and_10_translate_in_all_6_languages():
    from src.i18n import SUPPORTED_LANGUAGES, translate_sign

    for lang in SUPPORTED_LANGUAGES:
        for digit in ("0", "10"):
            out = translate_sign(digit, lang=lang)
            assert isinstance(out, str) and len(out) > 0

