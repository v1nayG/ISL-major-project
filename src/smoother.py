"""EMA prediction smoothing, dwell-time commit, sequence buffer, and sentence builder."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

import config
from src.i18n import translate_sentence


@dataclass
class SmoothResult:
    """Output of a single smoother update step."""

    label: Optional[str]                  # Top smoothed label (if conf >= threshold)
    confidence: float                     # Smoothed confidence for top label
    progress: float                       # Dwell commit progress in [0.0, 1.0]
    committed: Optional[str]              # Newly committed label on this frame (or None)
    top_k: List[Tuple[str, float]]        # Top-k (label, prob) pairs for UI bars


class PredictionSmoother:
    """Smooths class probabilities with EMA and commits a label after a dwell hold."""

    def __init__(
        self,
        labels: List[str],
        alpha: float = config.EMA_ALPHA,
        conf_threshold: float = config.CONF_THRESHOLD,
        dwell_seconds: float = config.DWELL_SECONDS,
        cooldown_seconds: float = config.COOLDOWN_SECONDS,
    ) -> None:
        self.labels = list(labels)
        self.alpha = float(alpha)
        self.conf_threshold = float(conf_threshold)
        self.dwell_seconds = float(dwell_seconds)
        self.cooldown_seconds = float(cooldown_seconds)

        self._ema: Optional[np.ndarray] = None
        self._candidate: Optional[str] = None
        self._hold_start: Optional[float] = None
        self._cooldown_until: float = 0.0
        self._last_committed: Optional[str] = None

    def reset(self) -> None:
        self._ema = None
        self._candidate = None
        self._hold_start = None

    def set_labels(self, labels: List[str]) -> None:
        self.labels = list(labels)
        self.reset()
        self._cooldown_until = 0.0
        self._last_committed = None

    def update(self, probs: np.ndarray, now: float, top_k: int = 3) -> SmoothResult:
        probs = np.asarray(probs, dtype=np.float32)
        if self._ema is None or self._ema.shape != probs.shape:
            self._ema = probs.copy()
        else:
            self._ema = self.alpha * probs + (1.0 - self.alpha) * self._ema

        top_indices = np.argsort(self._ema)[::-1][:top_k]
        top_list = [(self.labels[i], float(self._ema[i])) for i in top_indices]
        best_idx = int(top_indices[0])
        best_label = self.labels[best_idx]
        best_conf = float(self._ema[best_idx])

        committed: Optional[str] = None
        progress = 0.0

        if best_conf < self.conf_threshold:
            self._candidate = None
            self._hold_start = None
            return SmoothResult(None, best_conf, 0.0, None, top_list)

        # In cooldown? Only suppress repeating the exact same label briefly
        if now < self._cooldown_until and best_label == self._last_committed:
            return SmoothResult(best_label, best_conf, 1.0, None, top_list)

        if best_label != self._candidate:
            self._candidate = best_label
            self._hold_start = now
            progress = 0.0
        else:
            start = now if self._hold_start is None else self._hold_start
            elapsed = max(0.0, now - start)
            progress = min(1.0, elapsed / max(self.dwell_seconds, 1e-4))
            if progress >= 1.0:
                committed = best_label
                self._last_committed = best_label
                self._cooldown_until = now + self.cooldown_seconds
                self._hold_start = None
                self._candidate = None

        return SmoothResult(best_label, best_conf, progress, committed, top_list)


class SequenceBuffer:
    """Sliding window buffer of shape (seq_len, feature_dim) with hand-loss reset & motion gate."""

    def __init__(
        self,
        seq_len: int = config.SEQ_LEN,
        feature_dim: int = config.FEATURE_DIM,
        max_missing_frames: int = config.HAND_LOSS_RESET_FRAMES,
    ) -> None:
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self.max_missing_frames = max_missing_frames
        self._buf: deque[np.ndarray] = deque(maxlen=seq_len)
        self._missing = 0

    def push(self, vec: Optional[np.ndarray]) -> bool:
        """Push a frame vector (or None if no hand). Returns True if buffer was reset."""
        if vec is None:
            self._missing += 1
            if self._missing >= self.max_missing_frames and len(self._buf) > 0:
                self.reset()
                return True
            return False

        self._missing = 0
        self._buf.append(np.asarray(vec, dtype=np.float32))
        return False

    def reset(self) -> None:
        self._buf.clear()
        self._missing = 0

    def is_full(self) -> bool:
        return len(self._buf) == self.seq_len

    def __len__(self) -> int:
        return len(self._buf)

    def as_array(self) -> np.ndarray:
        """Return array of shape (seq_len, feature_dim) (zero-padded at start if not full)."""
        out = np.zeros((self.seq_len, self.feature_dim), dtype=np.float32)
        if self._buf:
            arr = np.stack(list(self._buf), axis=0)
            out[-len(arr) :] = arr
        return out

    def motion_energy(self, recent_frames: int = 12) -> float:
        """Mean frame-to-frame L1 movement across active hand landmarks."""
        if len(self._buf) < 2:
            return 0.0
        window = np.stack(list(self._buf)[-recent_frames:], axis=0)
        left_active = bool(np.any(window[:, 126] > 0.5))
        right_active = bool(np.any(window[:, 127] > 0.5))

        energies = []
        if left_active:
            energies.append(float(np.mean(np.abs(np.diff(window[:, :63], axis=0)))))
        if right_active:
            energies.append(float(np.mean(np.abs(np.diff(window[:, 63:126], axis=0)))))
        if not energies:
            # Fallback if synthetic vectors didn't set presence flags
            return float(np.mean(np.abs(np.diff(window[:, : config.BOTH_HANDS_SIZE], axis=0))))
        return max(energies)


class SentenceBuilder:
    """Builds text cleanly from static characters and dynamic words, supporting live re-translation."""

    def __init__(self) -> None:
        self._text: str = ""

    @property
    def text(self) -> str:
        return self._text

    def format_for_language(self, lang: str = "hi", use_web_fallback: bool = False) -> str:
        """Translate the accumulated canonical sentence into `lang`."""
        return translate_sentence(self._text, lang=lang, use_web_fallback=use_web_fallback)

    def add(self, token: str, is_word: bool = False) -> None:
        if not token:
            return
        if is_word:
            clean = token.replace("_", " ").strip()
            if self._text and not self._text.endswith(" "):
                self._text += " "
            self._text += clean + " "
        else:
            self._text += token

    def add_space(self) -> None:
        if self._text and not self._text.endswith(" "):
            self._text += " "

    def backspace(self) -> None:
        if self._text:
            self._text = self._text[:-1]

    def clear(self) -> None:
        self._text = ""
