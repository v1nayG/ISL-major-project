"""Starlette + Uvicorn backend for SignBridge (Auth, Translation, TTS Audio, Evaluation & Webcam WS)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

import config
from src.i18n import SUPPORTED_LANGUAGES, WORD_TRANSLATIONS, translate_sentence, translate_sign
from src.simple_gestures import SIMPLE_WORD_HINTS, SIMPLE_WORD_LABELS, SimpleWordTracker, detect_extra_number
from src.smoother import PredictionSmoother, SequenceBuffer
from src.speech import synthesize_mp3

USERS_PATH = config.DATA_DIR / "users.json"
FRONTEND_DIST = config.PROJECT_ROOT / "frontend" / "dist"


# ── Local PBKDF2 Auth Store ──────────────────────────────────────────────────

def _load_users() -> Dict[str, dict]:
    if not USERS_PATH.exists():
        return {}
    try:
        data = json.loads(USERS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_users(users: Dict[str, dict]) -> None:
    USERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    USERS_PATH.write_text(json.dumps(users, indent=2), encoding="utf-8")


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), digest.hex()


async def api_register(request: Request) -> JSONResponse:
    body = await request.json()
    name = str(body.get("name", "")).strip()
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", ""))

    if len(name) < 2:
        return JSONResponse({"ok": False, "error": "Please enter your full name (at least 2 characters)."}, status_code=400)
    if "@" not in email or "." not in email.split("@")[-1]:
        return JSONResponse({"ok": False, "error": "Please enter a valid email address."}, status_code=400)
    if len(password) < 6:
        return JSONResponse({"ok": False, "error": "Password must be at least 6 characters."}, status_code=400)

    users = _load_users()
    if email in users:
        return JSONResponse({"ok": False, "error": "An account with this email already exists."}, status_code=409)

    salt_hex, digest_hex = _hash_password(password)
    users[email] = {
        "name": name,
        "email": email,
        "salt": salt_hex,
        "password_hash": digest_hex,
    }
    _save_users(users)
    return JSONResponse({"ok": True, "user": {"name": name, "email": email}})


async def api_login(request: Request) -> JSONResponse:
    body = await request.json()
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", ""))

    users = _load_users()
    record = users.get(email)
    if not record:
        return JSONResponse({"ok": False, "error": "Invalid email or password."}, status_code=401)
    _, candidate = _hash_password(password, salt_hex=record["salt"])
    if not hmac.compare_digest(candidate, record["password_hash"]):
        return JSONResponse({"ok": False, "error": "Invalid email or password."}, status_code=401)
    return JSONResponse({"ok": True, "user": {"name": record["name"], "email": record["email"]}})


# ── Project Overview, Evaluation & Dataset APIs ──────────────────────────────

def _read_labels(path: Optional[Path]) -> List[str]:
    if not path or not Path(path).exists():
        return []
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return [str(x) for x in data] if isinstance(data, list) else []
    except Exception:
        return []


def _is_digit_label(label: str) -> bool:
    return str(label).strip().isdigit()


def _filter_static_probs(
    probs: np.ndarray,
    labels: List[str],
    subset: str,
) -> Tuple[np.ndarray, List[str]]:
    """Restrict static model probabilities to letters-only or numbers-only and renormalize."""
    if subset == "letters":
        keep = [i for i, lbl in enumerate(labels) if not _is_digit_label(lbl)]
    elif subset == "numbers":
        keep = [i for i, lbl in enumerate(labels) if _is_digit_label(lbl)]
    else:
        return np.asarray(probs, dtype=np.float32), list(labels)

    if not keep:
        return np.zeros(0, dtype=np.float32), []

    sub_labels = [labels[i] for i in keep]
    sub_probs = np.asarray(probs, dtype=np.float32)[keep]
    total = float(np.sum(sub_probs))
    if total > 1e-8:
        sub_probs = sub_probs / total
    else:
        sub_probs = np.zeros_like(sub_probs)
    return sub_probs, sub_labels


def _check_ml_available() -> bool:
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


def _collect_evaluations() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for lang_key, spec in config.SIGN_LANGUAGES.items():
        for kind_key, kind_label, prefix_key in [
            ("static", "Letters & Digits (Static MLP)", "static_prefix"),
            ("dynamic", "Word Gestures (1D-CNN + GRU)", "dynamic_prefix"),
        ]:
            prefix = spec.get(prefix_key)
            if not prefix:
                continue
            metrics_path = config.RESULTS_DIR / f"{prefix}_metrics.json"
            if not metrics_path.exists():
                continue
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            curves_exists = (config.RESULTS_DIR / f"{prefix}_curves.png").exists()
            cm_exists = (config.RESULTS_DIR / f"{prefix}_confusion_matrix.png").exists()
            items.append(
                {
                    "id": prefix,
                    "sign_lang": lang_key,
                    "sign_lang_name": spec["name"],
                    "short": spec["short"],
                    "kind": kind_key,
                    "kind_label": kind_label,
                    "test_accuracy": metrics.get("test_accuracy", 0.0),
                    "num_classes": metrics.get("num_classes", 0),
                    "test_samples": metrics.get("test_samples", 0),
                    "mean_inference_ms": metrics.get("mean_inference_ms"),
                    "curves_url": f"/results/{prefix}_curves.png" if curves_exists else None,
                    "confusion_url": f"/results/{prefix}_confusion_matrix.png" if cm_exists else None,
                    "report": metrics.get("report", {}),
                }
            )
    return items


async def api_overview(request: Request) -> JSONResponse:
    available = config.get_available_sign_languages()
    sign_languages = []
    for key, spec in available.items():
        static_labels = _read_labels(spec.get("static_labels"))
        letter_labels = [lbl for lbl in static_labels if not _is_digit_label(lbl)]
        base_number_labels = [lbl for lbl in static_labels if _is_digit_label(lbl)]
        number_labels = (
            (["0"] + base_number_labels + ["10"]) if base_number_labels else []
        )
        sign_languages.append(
            {
                "key": key,
                "name": spec["name"],
                "short": spec["short"],
                "has_static": spec["has_static"],
                "has_letters": bool(spec["has_static"] and letter_labels),
                "has_numbers": bool(spec["has_static"] and number_labels),
                "has_dynamic": spec["has_dynamic"],
                "default_output_lang": spec["default_output_lang"],
                "static_labels": static_labels,
                "letter_labels": letter_labels,
                "number_labels": number_labels,
                "dynamic_labels": _read_labels(spec.get("dynamic_labels")),
            }
        )

    evaluations = _collect_evaluations()
    dynamic_words = _read_labels(config.DYNAMIC_LABELS_PATH)
    return JSONResponse(
        {
            "ml_available": _check_ml_available(),
            "feature_dim": config.FEATURE_DIM,
            "seq_len": config.SEQ_LEN,
            "conf_threshold": config.CONF_THRESHOLD,
            "dwell_seconds": config.DWELL_SECONDS,
            "sign_languages": sign_languages,
            "output_languages": [
                {"code": code, "name": label} for code, label in SUPPORTED_LANGUAGES.items()
            ],
            "dynamic_words": dynamic_words,
            "conversational_words": sorted(WORD_TRANSLATIONS["en"].keys()),
            "evaluations": evaluations,
        }
    )


async def api_evaluation(request: Request) -> JSONResponse:
    return JSONResponse({"evaluations": _collect_evaluations()})


async def api_dataset(request: Request) -> JSONResponse:
    datasets = []
    for key, spec in config.SIGN_LANGUAGES.items():
        for kind_label, dir_key, labels_key in [
            ("Static Signs", "static_data", "static_labels"),
            ("Dynamic Word Clips", "dynamic_data", "dynamic_labels"),
        ]:
            directory = spec.get(dir_key)
            counts: Dict[str, int] = {}
            source = "local_npy"
            if directory and Path(directory).exists():
                for cdir in sorted([d for d in Path(directory).iterdir() if d.is_dir()]):
                    n = len(list(cdir.glob("*.npy")))
                    if n > 0:
                        counts[cdir.name] = n
                labels_file = spec.get(labels_key)
                if counts and labels_file and Path(labels_file).exists() and all(k.isdigit() for k in counts):
                    lbl_list = _read_labels(Path(labels_file))
                    if len(lbl_list) == len(counts):
                        counts = {lbl_list[i]: v for i, (_, v) in enumerate(sorted(counts.items()))}

            # Fallback to evaluated test-set class support counts when raw .npy data isn't stored in git
            if not counts:
                prefix = spec.get("static_prefix" if dir_key == "static_data" else "dynamic_prefix")
                metrics_path = config.RESULTS_DIR / f"{prefix}_metrics.json" if prefix else None
                if metrics_path and metrics_path.exists():
                    try:
                        report = json.loads(metrics_path.read_text(encoding="utf-8")).get("report", {})
                        counts = {
                            cls: int(vals["support"])
                            for cls, vals in report.items()
                            if isinstance(vals, dict) and "support" in vals and cls not in ("macro avg", "weighted avg")
                        }
                        source = "eval_test_split"
                    except Exception:
                        counts = {}

            if counts:
                datasets.append(
                    {
                        "id": f"{key}_{dir_key}",
                        "title": f"{spec['short']} — {kind_label}",
                        "full_name": spec["name"],
                        "source": source,
                        "num_classes": len(counts),
                        "total_samples": sum(counts.values()),
                        "counts": [{"label": k, "count": v} for k, v in counts.items()],
                    }
                )
    return JSONResponse({"datasets": datasets})


# ── Translation & Text-to-Speech Endpoints ───────────────────────────────────

async def api_translate(request: Request) -> JSONResponse:
    body = await request.json()
    text = str(body.get("text", ""))
    lang = str(body.get("lang", "hi"))
    use_web = bool(body.get("use_web_fallback", True))
    if lang not in SUPPORTED_LANGUAGES:
        lang = "hi"
    translated = translate_sentence(text, lang=lang, use_web_fallback=use_web)
    return JSONResponse({"canonical": text, "translated": translated, "lang": lang})


async def api_tts(request: Request) -> Response:
    text = request.query_params.get("text", "").strip()
    lang = request.query_params.get("lang", "hi").strip() or "hi"
    slow = request.query_params.get("slow", "0") in ("1", "true", "True")
    if lang not in SUPPORTED_LANGUAGES:
        lang = "hi"
    if not text:
        return JSONResponse({"error": "No text provided"}, status_code=400)

    mp3 = synthesize_mp3(text, lang=lang, slow=slow)
    if mp3 is None:
        return JSONResponse({"error": "TTS synthesis unavailable"}, status_code=503)
    return Response(content=mp3, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=86400"})


# ── Live Webcam WebSocket (CV + ML when installed) ───────────────────────────

_MODEL_CACHE: Dict[str, Any] = {}
_AVAIL_CACHE: Optional[Dict[str, Any]] = None


def _get_models_for(sign_lang: str, mode: str):
    global _AVAIL_CACHE
    from src.models import load_trained_model

    if _AVAIL_CACHE is None:
        _AVAIL_CACHE = config.get_available_sign_languages()
    spec = _AVAIL_CACHE.get(sign_lang)
    if not spec:
        return None, [], None, []

    s_model, s_labels = None, []
    d_model, d_labels = None, []
    if spec["has_static"] and mode in ("auto", "static", "letters", "numbers"):
        key = f"{sign_lang}:static"
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = load_trained_model(spec["static_model"], spec["static_labels"], fast=True)
        s_model, s_labels = _MODEL_CACHE[key]
    if spec["has_dynamic"] and mode in ("auto", "dynamic_ml"):
        key = f"{sign_lang}:dynamic"
        if key not in _MODEL_CACHE:
            _MODEL_CACHE[key] = load_trained_model(spec["dynamic_model"], spec["dynamic_labels"], fast=True)
        d_model, d_labels = _MODEL_CACHE[key]
    return s_model, s_labels, d_model, d_labels


async def ws_recognize(websocket: WebSocket) -> None:
    await websocket.accept()
    if not _check_ml_available():
        await websocket.send_json(
            {
                "ml_available": False,
                "status": "Preview mode: browser webcam works; install Python 3.10 requirements.txt for ML inference.",
            }
        )
        try:
            while True:
                await websocket.receive_text()
                await websocket.send_json({"ml_available": False, "hand_count": 0, "top_k": [], "progress": 0.0})
        except WebSocketDisconnect:
            return

    import cv2
    from src.tracker import HandTracker

    tracker = HandTracker()
    word_tracker = SimpleWordTracker()
    seq_buf = SequenceBuffer(seq_len=config.SEQ_LEN, feature_dim=config.FEATURE_DIM)
    s_smoother: Optional[PredictionSmoother] = None
    l_smoother: Optional[PredictionSmoother] = None
    n_smoother: Optional[PredictionSmoother] = None
    d_smoother: Optional[PredictionSmoother] = None
    w_smoother = PredictionSmoother(
        labels=SIMPLE_WORD_LABELS,
        alpha=0.60,
        conf_threshold=0.70,
        dwell_seconds=0.40,
        cooldown_seconds=0.90,
    )
    cur_cfg: Tuple[str, str, float, float] = ("", "", -1.0, -1.0)
    cached_models = (None, [], None, [])
    # Pre-warm default ISL static model immediately on connect so frame 1 is instant
    try:
        cached_models = await asyncio.to_thread(_get_models_for, "isl", "letters")
    except Exception:
        pass

    def _process_frame(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal s_smoother, l_smoother, n_smoother, d_smoother, w_smoother, cur_cfg, cached_models
        t0 = time.perf_counter()
        b64_frame = msg.get("frame", "")
        sign_lang = str(msg.get("sign_lang", "isl"))
        output_lang = str(msg.get("output_lang", "hi"))
        mode = str(msg.get("mode", "letters"))
        conf_th = float(msg.get("conf_th", config.CONF_THRESHOLD))
        dwell_s = float(msg.get("dwell_s", config.DWELL_SECONDS))

        if cur_cfg[:2] != (sign_lang, mode):
            cached_models = _get_models_for(sign_lang, mode)
        s_model, s_labels, d_model, d_labels = cached_models
        letter_labels = [lbl for lbl in s_labels if not _is_digit_label(lbl)]
        base_number_labels = [lbl for lbl in s_labels if _is_digit_label(lbl)]
        number_labels = (
            (["0"] + base_number_labels + ["10"]) if base_number_labels else []
        )

        if cur_cfg != (sign_lang, mode, conf_th, dwell_s):
            s_smoother = PredictionSmoother(labels=s_labels, conf_threshold=conf_th, dwell_seconds=dwell_s)
            l_smoother = PredictionSmoother(labels=letter_labels, conf_threshold=conf_th, dwell_seconds=dwell_s)
            n_smoother = PredictionSmoother(labels=number_labels, conf_threshold=conf_th, dwell_seconds=dwell_s)
            d_smoother = PredictionSmoother(
                labels=d_labels,
                alpha=0.50,
                conf_threshold=max(0.65, conf_th - 0.05),
                dwell_seconds=min(0.35, dwell_s),
                cooldown_seconds=1.4,
            )
            w_smoother = PredictionSmoother(
                labels=SIMPLE_WORD_LABELS,
                alpha=0.60,
                conf_threshold=max(0.65, conf_th),
                dwell_seconds=max(0.35, dwell_s),
                cooldown_seconds=0.90,
            )
            seq_buf.reset()
            cur_cfg = (sign_lang, mode, conf_th, dwell_s)

        if "," in b64_frame:
            b64_frame = b64_frame.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_frame)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None

        det = tracker.process(frame, draw=False)
        now = time.perf_counter()
        status = "No hand detected"
        top_k: List[Dict[str, Any]] = []
        progress = 0.0
        label = None
        localized_label = None
        confidence = 0.0
        committed_raw = None
        committed_translated = None
        committed_is_word = False

        def _format_top(items: List[Tuple[str, float]]) -> List[Dict[str, Any]]:
            return [
                {
                    "raw": lbl,
                    "localized": translate_sign(lbl, lang=output_lang),
                    "prob": round(float(prob), 4),
                }
                for lbl, prob in items
            ]

        def _predict(model, x: np.ndarray) -> np.ndarray:
            if hasattr(model, "predict_probs"):
                return model.predict_probs(x)
            return model(x, training=False).numpy()[0]

        if det.features is None:
            seq_buf.push(None)
            word_tracker.update(None)
            if s_smoother:
                s_smoother.reset()
            if l_smoother:
                l_smoother.reset()
            if n_smoother:
                n_smoother.reset()
            if d_smoother:
                d_smoother.reset()
            w_smoother.reset()
        elif mode == "dynamic":
            # Instant geometric detector for 19 easy demo words (incl. OK & animated COME_HERE)
            h_img, w_img = frame.shape[:2]
            aspect = float(w_img) / max(float(h_img), 1.0)
            probs = word_tracker.update(det.landmarks_2d, aspect=aspect)
            if probs is not None:
                res = w_smoother.update(probs, now)
                top_k = _format_top(res.top_k)
                progress = res.progress
                label = res.label
                confidence = res.confidence
                localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
                status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Show an easy word gesture"
                if res.committed:
                    committed_raw = res.committed
                    committed_translated = translate_sign(res.committed, lang=output_lang)
                    committed_is_word = True
                    if res.committed == "COME_HERE":
                        word_tracker.reset()
        elif s_model is None and d_model is None:
            status = "Tracking active (no trained model)"
        elif mode == "letters" and s_model is not None and l_smoother is not None:
            if not letter_labels:
                status = "No letter model for this language"
            else:
                raw_probs = _predict(s_model, det.features.reshape(1, -1))
                probs, _ = _filter_static_probs(raw_probs, s_labels, "letters")
                res = l_smoother.update(probs, now)
                top_k = _format_top(res.top_k)
                progress = res.progress
                label = res.label
                confidence = res.confidence
                localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
                status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Show a letter sign"
                if res.committed:
                    committed_raw = res.committed
                    committed_translated = translate_sign(res.committed, lang=output_lang)
                    committed_is_word = False
        elif mode == "numbers" and s_model is not None and n_smoother is not None:
            if not number_labels:
                n_smoother.reset()
                status = "No number model for this language"
            else:
                h_img, w_img = frame.shape[:2]
                aspect = float(w_img) / max(float(h_img), 1.0)
                extra_digit = detect_extra_number(det.landmarks_2d, aspect=aspect)
                if extra_digit in ("0", "10") and extra_digit in number_labels:
                    probs = np.full(len(number_labels), 0.004, dtype=np.float32)
                    probs[number_labels.index(extra_digit)] = 0.96
                    probs = probs / float(np.sum(probs))
                else:
                    raw_probs = _predict(s_model, det.features.reshape(1, -1))
                    base_probs, _ = _filter_static_probs(raw_probs, s_labels, "numbers")
                    probs = np.zeros(len(number_labels), dtype=np.float32)
                    for i_base, lbl in enumerate(base_number_labels):
                        probs[number_labels.index(lbl)] = base_probs[i_base]
                res = n_smoother.update(probs, now)
                top_k = _format_top(res.top_k)
                progress = res.progress
                label = res.label
                confidence = res.confidence
                localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
                status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Show a number sign (0-10)"
                if res.committed:
                    committed_raw = res.committed
                    committed_translated = translate_sign(res.committed, lang=output_lang)
                    committed_is_word = False
        elif mode == "static" and s_model is not None and s_smoother is not None:
            probs = _predict(s_model, det.features.reshape(1, -1))
            res = s_smoother.update(probs, now)
            top_k = _format_top(res.top_k)
            progress = res.progress
            label = res.label
            confidence = res.confidence
            localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
            status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Uncertain"
            if res.committed:
                committed_raw = res.committed
                committed_translated = translate_sign(res.committed, lang=output_lang)
                committed_is_word = len(committed_translated) > 1
        elif mode == "dynamic_ml" and d_model is not None and d_smoother is not None:
            seq_buf.push(det.features)
            if not seq_buf.is_full():
                status = f"Buffering {len(seq_buf)}/{config.SEQ_LEN}"
            elif seq_buf.motion_energy() < config.MOTION_THRESHOLD:
                status = "Idle (perform gesture)"
                d_smoother.reset()
            else:
                probs = _predict(d_model, seq_buf.as_array()[None, :, :])
                res = d_smoother.update(probs, now)
                top_k = _format_top(res.top_k)
                progress = res.progress
                label = res.label
                confidence = res.confidence
                localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
                status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Uncertain"
                if res.committed:
                    committed_raw = res.committed
                    committed_translated = translate_sign(res.committed, lang=output_lang)
                    committed_is_word = True
                    seq_buf.reset()
        else:
            seq_buf.push(det.features)
            energy = seq_buf.motion_energy() if seq_buf.is_full() else 0.0
            if d_model is not None and d_smoother is not None and seq_buf.is_full() and energy >= config.MOTION_THRESHOLD:
                probs_d = _predict(d_model, seq_buf.as_array()[None, :, :])
                if float(np.max(probs_d)) >= max(0.75, conf_th):
                    if s_smoother:
                        s_smoother.reset()
                    res = d_smoother.update(probs_d, now)
                    top_k = _format_top(res.top_k)
                    progress = res.progress
                    label = res.label
                    confidence = res.confidence
                    localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
                    status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Detecting motion..."
                    if res.committed:
                        committed_raw = res.committed
                        committed_translated = translate_sign(res.committed, lang=output_lang)
                        committed_is_word = True
                        seq_buf.reset()
                elif s_model is not None and s_smoother is not None:
                    d_smoother.reset()
                    probs = _predict(s_model, det.features.reshape(1, -1))
                    res = s_smoother.update(probs, now)
                    top_k = _format_top(res.top_k)
                    progress = res.progress
                    label = res.label
                    confidence = res.confidence
                    localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
                    status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Uncertain"
                    if res.committed:
                        committed_raw = res.committed
                        committed_translated = translate_sign(res.committed, lang=output_lang)
                        committed_is_word = len(committed_translated) > 1
            elif s_model is not None and s_smoother is not None:
                if d_smoother:
                    d_smoother.reset()
                probs = _predict(s_model, det.features.reshape(1, -1))
                res = s_smoother.update(probs, now)
                top_k = _format_top(res.top_k)
                progress = res.progress
                label = res.label
                confidence = res.confidence
                localized_label = translate_sign(res.label, lang=output_lang) if res.label else None
                status = f"{localized_label} ({confidence * 100:.0f}%)" if localized_label else "Uncertain"
                if res.committed:
                    committed_raw = res.committed
                    committed_translated = translate_sign(res.committed, lang=output_lang)
                    committed_is_word = len(committed_translated) > 1

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ml_available": True,
            "hand_count": det.hand_count,
            "landmarks": det.landmarks_2d or [],
            "label": label,
            "localized_label": localized_label,
            "confidence": round(float(confidence), 4),
            "progress": round(float(progress), 4),
            "top_k": top_k,
            "committed_raw": committed_raw,
            "committed_translated": committed_translated,
            "committed_is_word": committed_is_word,
            "latency_ms": round(latency_ms, 1),
            "status": status,
        }

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            payload = await asyncio.to_thread(_process_frame, msg)
            if payload is not None:
                await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        tracker.close()


# ── SPA Serving ──────────────────────────────────────────────────────────────

async def serve_spa(request: Request) -> Response:
    req_path = request.path_params.get("path", "")
    candidate = FRONTEND_DIST / req_path
    if req_path and candidate.is_file():
        return FileResponse(candidate)
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return JSONResponse({"error": "Frontend build not found. Run npm run build in frontend/."}, status_code=404)


routes = [
    Route("/api/auth/register", api_register, methods=["POST"]),
    Route("/api/auth/login", api_login, methods=["POST"]),
    Route("/api/overview", api_overview, methods=["GET"]),
    Route("/api/evaluation", api_evaluation, methods=["GET"]),
    Route("/api/dataset", api_dataset, methods=["GET"]),
    Route("/api/translate", api_translate, methods=["POST"]),
    Route("/api/tts", api_tts, methods=["GET"]),
    WebSocketRoute("/ws/recognize", ws_recognize),
    Mount("/results", StaticFiles(directory=str(config.RESULTS_DIR)), name="results"),
]

if (FRONTEND_DIST / "assets").exists():
    routes.append(Mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets"))

routes.append(Route("/{path:path}", serve_spa, methods=["GET"]))
routes.append(Route("/", serve_spa, methods=["GET"]))

app = Starlette(routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8501)
