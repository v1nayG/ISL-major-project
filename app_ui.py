"""Clean, minimal Streamlit interface for Multi-Sign-Language Real-Time Recognition."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

import cv2
import streamlit as st

import config
from src.i18n import SUPPORTED_LANGUAGES, translate_sign
from src.models import load_trained_model
from src.smoother import PredictionSmoother, SentenceBuilder, SequenceBuffer
from src.speech import SpeechEngine
from src.tracker import HandTracker

st.set_page_config(
    page_title="Sign Language Translator",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    #MainMenu, footer, header { visibility: hidden; }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
        max-width: 1180px;
    }
    .isl-header {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        border-bottom: 1px solid rgba(128, 128, 128, 0.22);
        padding-bottom: 0.65rem;
        margin-bottom: 1rem;
    }
    .isl-title {
        font-size: 1.45rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .isl-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        font-size: 0.76rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .isl-badge {
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        border: 1px solid rgba(16, 185, 129, 0.5);
        color: #10b981;
    }
    .isl-transcript {
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 6px;
        padding: 0.85rem 1rem;
        min-height: 82px;
        font-size: 1.15rem;
        font-weight: 500;
        line-height: 1.45;
        background: rgba(128, 128, 128, 0.05);
        margin-bottom: 0.6rem;
        word-break: break-word;
    }
    .isl-placeholder {
        opacity: 0.45;
        font-weight: 400;
        font-size: 0.95rem;
    }
    .isl-status-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        border: 1px solid rgba(128, 128, 128, 0.24);
        border-radius: 6px;
        padding: 0.55rem 0.85rem;
        margin-top: 0.5rem;
        font-size: 0.88rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .isl-pred-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.45rem;
        font-size: 0.85rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .isl-pred-label {
        width: 118px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-weight: 600;
    }
    .isl-pred-track {
        flex: 1;
        height: 6px;
        border-radius: 3px;
        background: rgba(128, 128, 128, 0.2);
        overflow: hidden;
    }
    .isl-pred-fill {
        height: 100%;
        border-radius: 3px;
        background: #2563eb;
    }
    .isl-pred-pct {
        width: 44px;
        text-align: right;
        opacity: 0.8;
    }
    .isl-dwell-track {
        width: 100%;
        height: 4px;
        border-radius: 2px;
        background: rgba(128, 128, 128, 0.2);
        overflow: hidden;
        margin: 0.35rem 0 0.75rem 0;
    }
    .isl-dwell-fill {
        height: 100%;
        background: #10b981;
    }
    .isl-section-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        opacity: 0.6;
        margin: 0.9rem 0 0.35rem 0;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_transcript(text: str) -> str:
    if text:
        return f'<div class="isl-transcript">{html.escape(text)}</div>'
    return '<div class="isl-transcript"><span class="isl-placeholder">Recognized text will appear here</span></div>'


def _render_status(left: str, right: str) -> str:
    return (
        f'<div class="isl-status-bar">'
        f"<span>{html.escape(left)}</span>"
        f"<span>{html.escape(right)}</span>"
        f"</div>"
    )


def _format_display_label(label: str, lang: str) -> str:
    loc = translate_sign(label, lang=lang)
    clean_orig = label.replace("_", " ")
    if loc and loc.upper() != clean_orig.upper():
        return f"{loc} ({clean_orig})"
    return loc


def _render_predictions(top_k, progress: float, lang: str) -> str:
    dwell_pct = int(max(0.0, min(1.0, progress)) * 100)
    parts = [
        f'<div class="isl-dwell-track"><div class="isl-dwell-fill" style="width:{dwell_pct}%"></div></div>'
    ]
    slots = list(top_k[:3]) if top_k else []
    while len(slots) < 3:
        slots.append(("—", 0.0))
    for lbl, prob in slots:
        shown = "—" if lbl == "—" else _format_display_label(str(lbl), lang)
        pct = max(0.0, min(100.0, prob * 100.0))
        parts.append(
            f'<div class="isl-pred-row">'
            f'<span class="isl-pred-label" title="{html.escape(shown)}">{html.escape(shown)}</span>'
            f'<div class="isl-pred-track"><div class="isl-pred-fill" style="width:{pct:.1f}%"></div></div>'
            f'<span class="isl-pred-pct">{pct:4.0f}%</span>'
            f"</div>"
        )
    return "".join(parts)


available_sign_langs = config.get_available_sign_languages()
badges_html = "".join(
    f'<span class="isl-badge">{html.escape(spec["short"])}</span>'
    for spec in available_sign_langs.values()
)
if not badges_html:
    badges_html = '<span class="isl-badge">Tracking Only</span>'

st.markdown(
    f"""
    <div class="isl-header">
        <h1 class="isl-title">Sign Language Translator</h1>
        <div class="isl-badges">{badges_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_metrics, tab_data = st.tabs(["Live", "Evaluation", "Dataset"])

with tab_metrics:
    found_any = False
    for key, spec in config.SIGN_LANGUAGES.items():
        for kind, prefix_key in [("Letters / Static", "static_prefix"), ("Words / Dynamic", "dynamic_prefix")]:
            prefix = spec.get(prefix_key)
            if not prefix:
                continue
            metrics_path = config.RESULTS_DIR / f"{prefix}_metrics.json"
            if not metrics_path.exists():
                continue
            found_any = True
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
            st.subheader(f"{spec['name']} — {kind}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
            c2.metric("Classes", metrics["num_classes"])
            c3.metric("Test Samples", metrics["test_samples"])
            lat = metrics.get("mean_inference_ms")
            c4.metric("Latency", f"{lat:.2f} ms" if lat is not None else "—")

            img_col1, img_col2 = st.columns(2)
            curves_path = config.RESULTS_DIR / f"{prefix}_curves.png"
            cm_path = config.RESULTS_DIR / f"{prefix}_confusion_matrix.png"
            if curves_path.exists():
                img_col1.image(str(curves_path), caption="Training Curves", use_container_width=True)
            if cm_path.exists():
                img_col2.image(str(cm_path), caption="Confusion Matrix", use_container_width=True)

    if not found_any:
        st.caption(
            "No evaluation results yet. Train a model to generate metrics and plots."
        )

with tab_data:
    for key, spec in config.SIGN_LANGUAGES.items():
        for heading, dir_key in [
            (f"{spec['name']} — Static", "static_data"),
            (f"{spec['name']} — Dynamic Words", "dynamic_data"),
        ]:
            directory = spec.get(dir_key)
            if not directory or not Path(directory).exists():
                continue
            counts = {}
            for cdir in sorted([d for d in Path(directory).iterdir() if d.is_dir()]):
                n = len(list(cdir.glob("*.npy")))
                if n > 0:
                    counts[cdir.name] = n
            if not counts:
                continue
            # Replace numeric folder indices with human-readable labels if available
            labels_file = spec.get("static_labels" if dir_key == "static_data" else "dynamic_labels")
            if labels_file and Path(labels_file).exists() and all(k.isdigit() for k in counts):
                with open(labels_file, "r", encoding="utf-8") as f:
                    lbl_list = json.load(f)
                if len(lbl_list) == len(counts):
                    counts = {lbl_list[i]: v for i, (_, v) in enumerate(sorted(counts.items()))}
            st.subheader(heading)
            m1, m2 = st.columns(2)
            m1.metric("Classes", len(counts))
            m2.metric("Samples", sum(counts.values()))
            st.bar_chart(counts)

with tab_live:
    if "sentence_builder" not in st.session_state:
        st.session_state.sentence_builder = SentenceBuilder()
    if "running" not in st.session_state:
        st.session_state.running = False
    if "speech_engine" not in st.session_state:
        st.session_state.speech_engine = SpeechEngine(enabled=True, default_lang="hi")

    view_col, ctrl_col = st.columns([1.65, 1.0], gap="large")

    with view_col:
        frame_placeholder = st.empty()
        status_placeholder = st.empty()

    with ctrl_col:
        sign_keys = list(available_sign_langs.keys())
        if sign_keys:
            sign_lang = st.selectbox(
                "1. Sign Language (Translating From)",
                sign_keys,
                index=0,
                format_func=lambda k: available_sign_langs[k]["name"],
            )
            spec = available_sign_langs[sign_lang]
            static_ok = spec["has_static"]
            dynamic_ok = spec["has_dynamic"]
        else:
            sign_lang = "track-only"
            spec = None
            static_ok = False
            dynamic_ok = False

        lang_keys = list(SUPPORTED_LANGUAGES.keys())
        default_out = spec["default_output_lang"] if spec else "hi"
        default_idx = lang_keys.index(default_out) if default_out in lang_keys else 0

        lang_col, voice_col = st.columns([1.3, 1.0])
        with lang_col:
            lang = st.selectbox(
                "2. Output Language (To)",
                lang_keys,
                index=default_idx,
                format_func=lambda k: SUPPORTED_LANGUAGES[k],
            )
        with voice_col:
            st.markdown("<div style='height: 1.75rem'></div>", unsafe_allow_html=True)
            auto_speak = st.checkbox("Auto-Speak signs", value=True)

        available_modes = []
        if static_ok and dynamic_ok:
            available_modes.append("auto")
        if static_ok:
            available_modes.append("static")
        if dynamic_ok:
            available_modes.append("dynamic")
        if not available_modes:
            available_modes = ["track-only"]

        mode = st.radio(
            "Recognition Mode",
            available_modes,
            horizontal=True,
            format_func=lambda m: {
                "auto": "Auto (Words + Letters)",
                "static": "Letters / Signs",
                "dynamic": "Words",
                "track-only": "Tracking Preview",
            }[m],
        )

        b1, b2 = st.columns(2)
        if b1.button("Start Camera", use_container_width=True, type="primary"):
            st.session_state.running = True
        if b2.button("Stop", use_container_width=True):
            st.session_state.running = False

        st.markdown('<div class="isl-section-label">Transcript</div>', unsafe_allow_html=True)
        sentence_box = st.empty()
        sentence_box.markdown(
            _render_transcript(st.session_state.sentence_builder.text),
            unsafe_allow_html=True,
        )

        sb1, sb2, sb3, sb4 = st.columns(4)
        if sb1.button("Space", use_container_width=True):
            st.session_state.sentence_builder.add_space()
            sentence_box.markdown(
                _render_transcript(st.session_state.sentence_builder.text),
                unsafe_allow_html=True,
            )
        if sb2.button("Delete", use_container_width=True):
            st.session_state.sentence_builder.backspace()
            sentence_box.markdown(
                _render_transcript(st.session_state.sentence_builder.text),
                unsafe_allow_html=True,
            )
        if sb3.button("Clear", use_container_width=True):
            st.session_state.sentence_builder.clear()
            sentence_box.markdown(
                _render_transcript(st.session_state.sentence_builder.text),
                unsafe_allow_html=True,
            )
        if sb4.button("Speak", use_container_width=True):
            st.session_state.speech_engine.speak(
                st.session_state.sentence_builder.text, lang=lang
            )

        st.markdown('<div class="isl-section-label">Top Predictions</div>', unsafe_allow_html=True)
        pred_placeholder = st.empty()
        pred_placeholder.markdown(_render_predictions([], 0.0, lang), unsafe_allow_html=True)

        with st.expander("Settings"):
            conf_th = st.slider("Confidence Threshold", 0.40, 0.95, float(config.CONF_THRESHOLD), 0.05)
            dwell_s = st.slider("Hold to Commit (s)", 0.3, 1.5, float(config.DWELL_SECONDS), 0.1)
            cam_idx = st.number_input("Camera Index", min_value=0, max_value=5, value=config.CAMERA_INDEX)

    if st.session_state.running:
        s_model, s_labels = (
            load_trained_model(spec["static_model"], spec["static_labels"])
            if (spec and static_ok and mode in ("auto", "static"))
            else (None, [])
        )
        d_model, d_labels = (
            load_trained_model(spec["dynamic_model"], spec["dynamic_labels"])
            if (spec and dynamic_ok and mode in ("auto", "dynamic"))
            else (None, [])
        )

        cap = cv2.VideoCapture(int(cam_idx))
        if not cap.isOpened():
            status_placeholder.markdown(
                _render_status("Camera not found", "Check connection"),
                unsafe_allow_html=True,
            )
            st.session_state.running = False
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
            s_smoother = PredictionSmoother(
                labels=s_labels, conf_threshold=conf_th, dwell_seconds=dwell_s
            )
            d_smoother = PredictionSmoother(
                labels=d_labels,
                alpha=0.50,
                conf_threshold=max(0.65, conf_th - 0.05),
                dwell_seconds=min(0.35, dwell_s),
                cooldown_seconds=1.4,
            )
            seq_buf = SequenceBuffer(seq_len=config.SEQ_LEN, feature_dim=config.FEATURE_DIM)
            speech = st.session_state.speech_engine
            prev_t = time.perf_counter()
            fps = 0.0

            def _commit(raw_label: str, is_dynamic_word: bool) -> None:
                localized = translate_sign(raw_label, lang=lang)
                treat_as_word = is_dynamic_word or len(localized) > 1
                st.session_state.sentence_builder.add(localized, is_word=treat_as_word)
                sentence_box.markdown(
                    _render_transcript(st.session_state.sentence_builder.text),
                    unsafe_allow_html=True,
                )
                if auto_speak:
                    speech.speak(localized, lang=lang)

            try:
                with HandTracker() as tracker:
                    while st.session_state.running:
                        ok, frame = cap.read()
                        if not ok:
                            continue
                        frame = cv2.flip(frame, 1)
                        det = tracker.process(frame, draw=True)
                        now = time.perf_counter()
                        dt = max(now - prev_t, 1e-6)
                        fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                        prev_t = now

                        left_status = "No hand detected"
                        top_k = []
                        progress = 0.0

                        if det.features is None:
                            seq_buf.push(None)
                            s_smoother.reset()
                            d_smoother.reset()
                        elif s_model is None and d_model is None:
                            left_status = "Tracking active (no trained model)"
                        elif mode == "static" and s_model is not None:
                            probs = s_model(det.features.reshape(1, -1), training=False).numpy()[0]
                            res = s_smoother.update(probs, now)
                            top_k, progress = res.top_k, res.progress
                            if res.committed:
                                _commit(res.committed, is_dynamic_word=False)
                            left_status = (
                                f"{_format_display_label(res.label, lang)} ({res.confidence * 100:.0f}%)"
                                if res.label
                                else "Uncertain"
                            )
                        elif mode == "dynamic" and d_model is not None:
                            seq_buf.push(det.features)
                            if not seq_buf.is_full():
                                left_status = f"Buffering {len(seq_buf)}/{config.SEQ_LEN}"
                            elif seq_buf.motion_energy() < config.MOTION_THRESHOLD:
                                left_status = "Idle (perform gesture)"
                                d_smoother.reset()
                            else:
                                probs = d_model(seq_buf.as_array()[None, :, :], training=False).numpy()[0]
                                res = d_smoother.update(probs, now)
                                top_k, progress = res.top_k, res.progress
                                if res.committed:
                                    _commit(res.committed, is_dynamic_word=True)
                                    seq_buf.reset()
                                left_status = (
                                    f"{_format_display_label(res.label, lang)} ({res.confidence * 100:.0f}%)"
                                    if res.label
                                    else "Uncertain"
                                )
                        else:
                            seq_buf.push(det.features)
                            energy = seq_buf.motion_energy() if seq_buf.is_full() else 0.0

                            if d_model is not None and seq_buf.is_full() and energy >= config.MOTION_THRESHOLD:
                                s_smoother.reset()
                                probs = d_model(seq_buf.as_array()[None, :, :], training=False).numpy()[0]
                                res = d_smoother.update(probs, now)
                                top_k, progress = res.top_k, res.progress
                                if res.committed:
                                    _commit(res.committed, is_dynamic_word=True)
                                    seq_buf.reset()
                                left_status = (
                                    f"{_format_display_label(res.label, lang)} ({res.confidence * 100:.0f}%)"
                                    if res.label
                                    else "Detecting motion..."
                                )
                            elif s_model is not None:
                                d_smoother.reset()
                                probs = s_model(det.features.reshape(1, -1), training=False).numpy()[0]
                                res = s_smoother.update(probs, now)
                                top_k, progress = res.top_k, res.progress
                                if res.committed:
                                    _commit(res.committed, is_dynamic_word=False)
                                left_status = (
                                    f"{_format_display_label(res.label, lang)} ({res.confidence * 100:.0f}%)"
                                    if res.label
                                    else "Uncertain"
                                )

                        rgb = cv2.cvtColor(det.annotated, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(rgb, channels="RGB", use_container_width=True)
                        status_placeholder.markdown(
                            _render_status(left_status, f"{fps:4.1f} FPS | Hands: {det.hand_count}"),
                            unsafe_allow_html=True,
                        )
                        pred_placeholder.markdown(
                            _render_predictions(top_k, progress, lang),
                            unsafe_allow_html=True,
                        )
            finally:
                cap.release()
    else:
        frame_placeholder.markdown(
            '<div style="aspect-ratio:4/3;border:1px dashed rgba(128,128,128,0.3);'
            'border-radius:6px;display:flex;align-items:center;justify-content:center;'
            'color:rgba(128,128,128,0.7);font-size:0.95rem;">Camera feed inactive</div>',
            unsafe_allow_html=True,
        )
        status_placeholder.markdown(
            _render_status("Idle", "Select Start Camera to begin"),
            unsafe_allow_html=True,
        )
