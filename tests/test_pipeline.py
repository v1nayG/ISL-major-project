"""Automated unit tests for the ISL recognition pipeline."""

from __future__ import annotations

import numpy as np
import pytest

import config
from src.dataset import (
    augment_dynamic_sequence,
    augment_static_vector,
    load_dynamic_dataset,
    load_static_dataset,
    save_dynamic_clip,
    save_static_sample,
)
from src.i18n import translate_sentence, translate_sign
from src.smoother import PredictionSmoother, SentenceBuilder, SequenceBuffer
from src.tracker import extract_features_from_hands


def _make_hand(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
    pts[0] = np.array([0.5, 0.7, 0.0], dtype=np.float32)  # wrist
    pts[9] = np.array([0.5, 0.5, 0.0], dtype=np.float32)  # middle MCP (palm scale = 0.2)
    return pts


def test_single_hand_zero_pads_other_hand():
    left = _make_hand(1)
    vec = extract_features_from_hands(left, None)
    assert vec.shape == (config.FEATURE_DIM,)
    assert vec.dtype == np.float32
    assert vec[126] == 1.0
    assert vec[127] == 0.0
    assert np.allclose(vec[63:126], 0.0)
    assert np.allclose(vec[128:131], 0.0)


def test_two_hands_fills_full_131_vector():
    left = _make_hand(1)
    right = _make_hand(2) + np.array([0.2, -0.05, 0.0], dtype=np.float32)
    vec = extract_features_from_hands(left, right)
    assert vec.shape == (config.FEATURE_DIM,)
    assert vec[126] == 1.0 and vec[127] == 1.0
    assert not np.allclose(vec[128:131], 0.0)


def test_position_and_scale_invariance():
    left = _make_hand(3)
    right = _make_hand(4) + np.array([0.25, 0.0, 0.0], dtype=np.float32)
    base = extract_features_from_hands(left, right)

    # Translate and scale both hands uniformly
    shift = np.array([-0.15, 0.12, 0.05], dtype=np.float32)
    scale = 1.75
    transformed = extract_features_from_hands(
        (left + shift) * scale,
        (right + shift) * scale,
    )
    assert np.allclose(base, transformed, atol=1e-4)


def test_canonical_handedness_invariance():
    # Single hand in either argument yields the exact same vector (slot 0)
    h = _make_hand(7)
    assert np.allclose(
        extract_features_from_hands(h, None),
        extract_features_from_hands(None, h),
    )

    # Two hands in either order yield the exact same X-sorted vector
    h_left = _make_hand(8)
    h_right = _make_hand(9) + np.array([0.4, 0.0, 0.0], dtype=np.float32)
    assert np.allclose(
        extract_features_from_hands(h_left, h_right),
        extract_features_from_hands(h_right, h_left),
    )


def test_smoother_threshold_and_dwell_commit():
    labels = ["A", "B", "C"]
    smoother = PredictionSmoother(
        labels, alpha=1.0, conf_threshold=0.80, dwell_seconds=0.5, cooldown_seconds=1.0
    )

    # Boundary: exactly 0.80 should be accepted
    res = smoother.update(np.array([0.80, 0.10, 0.10]), now=0.0)
    assert res.label == "A"
    assert res.committed is None

    # After 0.5s hold -> commits once
    res = smoother.update(np.array([0.90, 0.05, 0.05]), now=0.55)
    assert res.committed == "A"

    # During cooldown -> does NOT spam A again
    res = smoother.update(np.array([0.95, 0.02, 0.03]), now=0.90)
    assert res.committed is None

    # Below threshold -> ignored
    res = smoother.update(np.array([0.50, 0.30, 0.20]), now=2.0)
    assert res.label is None


def test_sequence_buffer_reset_and_motion_energy():
    buf = SequenceBuffer(seq_len=5, feature_dim=config.FEATURE_DIM, max_missing_frames=2)
    static_vec = extract_features_from_hands(_make_hand(1), None)

    for _ in range(5):
        buf.push(static_vec)
    assert buf.is_full()
    assert buf.motion_energy() == pytest.approx(0.0, abs=1e-6)

    # Push moving frames
    moved = static_vec.copy()
    moved[:63] += 0.2
    buf.push(moved)
    assert buf.motion_energy() > config.MOTION_THRESHOLD

    # Missing frames trigger automatic reset
    assert buf.push(None) is False
    assert buf.push(None) is True
    assert len(buf) == 0


def test_sentence_builder_controls():
    sb = SentenceBuilder()
    sb.add("H")
    sb.add("I")
    sb.add_space()
    sb.add("THANK_YOU", is_word=True)
    assert sb.text == "HI THANK YOU "
    sb.backspace()
    sb.clear()
    assert sb.text == ""


def test_augmentation_preserves_shape_and_flags():
    rng = np.random.default_rng(42)
    vec = extract_features_from_hands(_make_hand(5), None)
    aug = augment_static_vector(vec, rng)
    assert aug.shape == (config.FEATURE_DIM,)
    assert set(aug[126:128].tolist()).issubset({0.0, 1.0})

    seq = np.stack([vec for _ in range(config.SEQ_LEN)], axis=0)
    aug_seq = augment_dynamic_sequence(seq, rng)
    assert aug_seq.shape == (config.SEQ_LEN, config.FEATURE_DIM)


def test_dataset_save_and_load_roundtrip(tmp_path):
    static_dir = tmp_path / "static"
    for label in ["A", "B"]:
        for i in range(4):
            save_static_sample(label, extract_features_from_hands(_make_hand(i), None), static_dir)
    X, y, labels = load_static_dataset(static_dir)
    assert X.shape == (8, config.FEATURE_DIM)
    assert labels == ["A", "B"]

    dyn_dir = tmp_path / "dynamic"
    clip = np.zeros((config.SEQ_LEN, config.FEATURE_DIM), dtype=np.float32)
    save_dynamic_clip("HELLO", clip, dyn_dir)
    Xd, yd, dlabels = load_dynamic_dataset(dyn_dir)
    assert Xd.shape == (1, config.SEQ_LEN, config.FEATURE_DIM)
    assert dlabels == ["HELLO"]


def test_indian_language_translations():
    assert translate_sign("HELLO", "hi") == "नमस्ते"
    assert translate_sign("THANK_YOU", "kn") == "ಧನ್ಯವಾದಗಳು"
    assert translate_sign("HELLO", "ta") == "வணக்கம்"
    assert translate_sign("5", "hi") == "पाँच"
    assert translate_sign("A", "hi") == "A"
    assert translate_sign("क", "hi") == "क"
    assert translate_sign("क", "en") == "ka"
    assert translate_sign("क", "kn") == "ಕ"
    assert translate_sign("HELP", "hi") == "मदद"
    assert translate_sign("WATER", "ta") == "தண்ணீர்"
    assert translate_sign("PLEASE", "te") == "దయచేసి"


def test_sentence_translation_phrases_and_fingerspelling():
    assert translate_sentence("GOOD MORNING THANK YOU", "hi") == "सुप्रभात धन्यवाद"
    assert translate_sentence("I NEED WATER", "kn") == "ನನಗೆ ನೀರು ಬೇಕು"
    assert translate_sentence("HELLO HELP", "mr") == "नमस्कार मदत"

    sb = SentenceBuilder()
    sb.add("HELLO", is_word=True)
    sb.add("W")
    sb.add("A")
    sb.add("T")
    sb.add("E")
    sb.add("R")
    assert sb.format_for_language("hi") == "नमस्ते पानी"
    assert sb.format_for_language("ta") == "வணக்கம் தண்ணீர்"
