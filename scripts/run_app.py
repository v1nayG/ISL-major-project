"""Real-time ISL detection and recognition OpenCV app (Static + Dynamic + TTS)."""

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
from src.i18n import SUPPORTED_LANGUAGES, translate_sentence, translate_sign
from src.models import load_trained_model
from src.smoother import PredictionSmoother, SentenceBuilder, SequenceBuffer
from src.speech import SpeechEngine
from src.tracker import HandTracker


def _blend_rect(frame: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color, alpha: float = 0.72) -> None:
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(frame.shape[1], p2[0]), min(frame.shape[0], p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _draw_corner_box(frame: np.ndarray, bbox: tuple[int, int, int, int], color, thickness: int = 2, length: int = 16) -> None:
    x1, y1, x2, y2 = bbox
    ln = min(length, (x2 - x1) // 3, (y2 - y1) // 3)
    # Top-left, top-right, bottom-left, bottom-right
    cv2.line(frame, (x1, y1), (x1 + ln, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + ln), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2 - ln, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + ln), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1 + ln, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - ln), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2 - ln, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - ln), color, thickness, cv2.LINE_AA)


def _draw_hud(
    frame: np.ndarray,
    mode: str,
    fps: float,
    latency_ms: float,
    hand_count: int,
    label: str | None,
    confidence: float,
    progress: float,
    top_k,
    sentence: str,
    bbox,
    status_msg: str = "",
) -> None:
    h, w = frame.shape[:2]
    bar_bg = (22, 24, 28)
    accent = (129, 185, 16) if mode in ("static", "auto") else (60, 175, 245)  # BGR: muted emerald / warm amber

    # Subtle translucent top header
    _blend_rect(frame, (0, 0), (w, 42), bar_bg, alpha=0.75)
    mode_text = {
        "auto": "AUTO (WORDS + LETTERS)",
        "static": "LETTERS",
        "dynamic": "WORDS",
        "track": "TRACKING",
    }.get(mode, mode.upper())
    cv2.putText(frame, mode_text, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, accent, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"{fps:4.1f} FPS  |  {latency_ms:4.1f} ms  |  Hands {hand_count}",
        (w - 265, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 214, 220),
        1,
        cv2.LINE_AA,
    )

    # Clean corner brackets & compact label tag
    if bbox is not None:
        _draw_corner_box(frame, bbox, accent, thickness=2)
        if label:
            x1, y1, _, _ = bbox
            tag = f"{label}  {confidence * 100:.0f}%"
            (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            ty = max(50, y1 - 10)
            _blend_rect(frame, (x1, ty - 22), (x1 + tw + 16, ty + 6), bar_bg, alpha=0.82)
            cv2.putText(frame, tag, (x1 + 8, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 247, 250), 1, cv2.LINE_AA)

    # Thin integrated dwell progress bar along the bottom edge of the top header
    if label and progress > 0:
        fill_w = int(w * min(1.0, progress))
        cv2.line(frame, (0, 42), (fill_w, 42), accent, 3)

    # Compact top-3 readout (top-right, clean translucent card)
    if top_k:
        card_x1, card_x2 = w - 168, w - 12
        card_y1 = 54
        _blend_rect(frame, (card_x1, card_y1), (card_x2, card_y1 + 66), bar_bg, alpha=0.68)
        for idx, (lbl, prob) in enumerate(top_k[:3]):
            ry = card_y1 + 17 + idx * 20
            cv2.putText(frame, f"{lbl[:9]:<9}", (card_x1 + 8, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 224, 230), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{prob * 100:3.0f}%", (card_x2 - 40, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 178, 190), 1, cv2.LINE_AA)

    # Subtle bottom transcript bar
    _blend_rect(frame, (0, h - 58), (w, h), bar_bg, alpha=0.78)
    if status_msg and not sentence:
        shown = status_msg
        color = (165, 172, 184)
    else:
        shown = sentence[-50:] if len(sentence) > 50 else (sentence or "Ready")
        color = (245, 247, 250) if sentence else (140, 146, 158)

    cv2.putText(frame, shown, (14, h - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)
    cv2.putText(
        frame,
        "Space: space  Bksp: del  C: clear  S: speak  V: auto-voice  L: lang  M: mode  Q: quit",
        (14, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (145, 152, 164),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Sign Language Translator")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--sign-lang", choices=list(config.SIGN_LANGUAGES.keys()), default="isl")
    parser.add_argument("--mode", choices=["auto", "static", "dynamic"], default="auto")
    parser.add_argument("--lang", choices=list(SUPPORTED_LANGUAGES.keys()), default="hi")
    parser.add_argument("--no-tts", action="store_true")
    parser.add_argument("--track-only", action="store_true", help="Run webcam hand tracking only (no model required)")
    args = parser.parse_args()

    static_model, static_labels = None, []
    dynamic_model, dynamic_labels = None, []
    spec = config.SIGN_LANGUAGES[args.sign_lang]

    if not args.track_only:
        if spec["static_model"] and Path(spec["static_model"]).exists() and Path(spec["static_labels"]).exists():
            static_model, static_labels = load_trained_model(
                spec["static_model"], spec["static_labels"]
            )
            print(f"[{spec['short']}] Loaded static model ({len(static_labels)} classes)")
        if spec["dynamic_model"] and Path(spec["dynamic_model"]).exists() and Path(spec["dynamic_labels"]).exists():
            dynamic_model, dynamic_labels = load_trained_model(
                spec["dynamic_model"], spec["dynamic_labels"]
            )
            print(f"[{spec['short']}] Loaded dynamic model ({len(dynamic_labels)} words)")

        if static_model is None and dynamic_model is None:
            print(
                f"No trained model found for '{args.sign_lang}'. Launching in --track-only preview mode."
            )
            args.track_only = True

    mode = args.mode
    if not args.track_only:
        if mode == "auto" and not (static_model is not None and dynamic_model is not None):
            mode = "static" if static_model is not None else "dynamic"
        elif mode == "static" and static_model is None:
            mode = "dynamic"
        elif mode == "dynamic" and dynamic_model is None:
            mode = "static"

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Camera not found")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    lang_codes = list(SUPPORTED_LANGUAGES.keys())
    lang = args.lang
    auto_speak = not args.no_tts
    speech = SpeechEngine(enabled=not args.no_tts, default_lang=lang)
    sentence = SentenceBuilder()
    seq_buf = SequenceBuffer(seq_len=config.SEQ_LEN, feature_dim=config.FEATURE_DIM)
    s_smoother = PredictionSmoother(labels=static_labels)
    d_smoother = PredictionSmoother(
        labels=dynamic_labels,
        alpha=0.50,
        conf_threshold=max(0.65, config.CONF_THRESHOLD - 0.05),
        dwell_seconds=min(0.35, config.DWELL_SECONDS),
        cooldown_seconds=1.4,
    )

    prev_t = time.perf_counter()
    fps = 0.0

    try:
        with HandTracker() as tracker:
            while True:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    continue
                frame = cv2.flip(frame, 1)
                det = tracker.process(frame, draw=True)
                now = time.perf_counter()

                label, conf, progress, top_k = None, 0.0, 0.0, []
                status_msg = ""

                if det.features is None:
                    status_msg = "No hand detected"
                    if seq_buf.push(None):
                        d_smoother.reset()
                    s_smoother.reset()
                elif args.track_only:
                    status_msg = "Tracking OK (131-D features ready — train a model to classify)"
                elif mode == "static" and static_model is not None:
                    probs = static_model(det.features.reshape(1, -1), training=False).numpy()[0]
                    res = s_smoother.update(probs, now)
                    label, conf, progress, top_k = res.label, res.confidence, res.progress, res.top_k
                    if res.committed:
                        sentence.add(res.committed, is_word=False)
                        if auto_speak:
                            speech.speak(translate_sign(res.committed, lang=lang), lang=lang)
                elif mode == "dynamic" and dynamic_model is not None:
                    seq_buf.push(det.features)
                    if not seq_buf.is_full():
                        status_msg = f"Buffering gesture... {len(seq_buf)}/{config.SEQ_LEN}"
                    elif seq_buf.motion_energy() < config.MOTION_THRESHOLD:
                        status_msg = "Idle (perform sign motion)"
                        d_smoother.reset()
                    else:
                        probs = dynamic_model(seq_buf.as_array()[None, :, :], training=False).numpy()[0]
                        res = d_smoother.update(probs, now)
                        label, conf, progress, top_k = res.label, res.confidence, res.progress, res.top_k
                        if res.committed:
                            sentence.add(res.committed, is_word=True)
                            if auto_speak:
                                speech.speak(translate_sign(res.committed, lang=lang), lang=lang)
                            seq_buf.reset()
                else:
                    seq_buf.push(det.features)
                    energy = seq_buf.motion_energy() if seq_buf.is_full() else 0.0
                    if dynamic_model is not None and seq_buf.is_full() and energy >= config.MOTION_THRESHOLD:
                        s_smoother.reset()
                        probs = dynamic_model(seq_buf.as_array()[None, :, :], training=False).numpy()[0]
                        res = d_smoother.update(probs, now)
                        label, conf, progress, top_k = res.label, res.confidence, res.progress, res.top_k
                        if res.committed:
                            sentence.add(res.committed, is_word=True)
                            if auto_speak:
                                speech.speak(translate_sign(res.committed, lang=lang), lang=lang)
                            seq_buf.reset()
                    elif static_model is not None:
                        d_smoother.reset()
                        probs = static_model(det.features.reshape(1, -1), training=False).numpy()[0]
                        res = s_smoother.update(probs, now)
                        label, conf, progress, top_k = res.label, res.confidence, res.progress, res.top_k
                        if res.committed:
                            sentence.add(res.committed, is_word=False)
                            if auto_speak:
                                speech.speak(translate_sign(res.committed, lang=lang), lang=lang)

                latency_ms = (time.perf_counter() - t0) * 1000.0
                dt = max(now - prev_t, 1e-6)
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                prev_t = now

                _draw_hud(
                    det.annotated,
                    mode="track" if args.track_only else mode,
                    fps=fps,
                    latency_ms=latency_ms,
                    hand_count=det.hand_count,
                    label=label,
                    confidence=conf,
                    progress=progress,
                    top_k=top_k,
                    sentence=sentence.text,
                    bbox=det.bbox,
                    status_msg=status_msg,
                )

                cv2.imshow("Real-Time ISL Recognition", det.annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    sentence.clear()
                elif key == ord(" "):
                    sentence.add_space()
                elif key in (8, 127):  # Backspace
                    sentence.backspace()
                elif key == ord("s"):
                    spoken = translate_sentence(sentence.text, lang=lang, use_web_fallback=True)
                    speech.speak(spoken or sentence.text, lang=lang)
                elif key == ord("v"):
                    auto_speak = not auto_speak
                    print(f"Auto-speak: {'ON' if auto_speak else 'OFF'}")
                elif key == ord("l"):
                    lang = lang_codes[(lang_codes.index(lang) + 1) % len(lang_codes)]
                    print(f"Voice language: {SUPPORTED_LANGUAGES[lang]}")
                elif key == ord("m") and not args.track_only:
                    cycle = []
                    if static_model is not None and dynamic_model is not None:
                        cycle.append("auto")
                    if static_model is not None:
                        cycle.append("static")
                    if dynamic_model is not None:
                        cycle.append("dynamic")
                    if len(cycle) > 1:
                        mode = cycle[(cycle.index(mode) + 1) % len(cycle)]
                        s_smoother.reset()
                        d_smoother.reset()
                        seq_buf.reset()
    finally:
        speech.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
