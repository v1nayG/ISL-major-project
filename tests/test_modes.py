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
