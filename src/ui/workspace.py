"""Main SignBridge translator workspace using white 21st.dev & affectUI Clean components."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

import streamlit as st

import config
from src.i18n import SUPPORTED_LANGUAGES, translate_sign
from src.smoother import PredictionSmoother, SentenceBuilder, SequenceBuffer
from src.ui.styles import CAMERA_ICON_SVG


def _render_cam_empty(title: str, text: str) -> str:
    """Render an affectUI Clean Empty State inside the 4:3 webcam viewport."""
    return (
        '<div class="sb-cam-empty">'
        f'<div class="sb-cam-icon-tile">{CAMERA_ICON_SVG}</div>'
        f'<p class="sb-cam-title">{html.escape(title)}</p>'
        f'<p class="sb-cam-text">{html.escape(text)}</p>'
        "</div>"
    )


def _render_transcript(text: str) -> str:
    if text:
        return f'<div class="sb-transcript">{html.escape(text)}</div>'
    return '<div class="sb-transcript"><span class="sb-placeholder">Recognized letters and words will appear here...</span></div>'


def _render_status(left: str, right: str, active: bool = False) -> str:
    if active:
        left_html = f'<span class="sb-status-live"><span class="sb-status-dot"></span>{html.escape(left)}</span>'
    else:
        left_html = f"<span>{html.escape(left)}</span>"
    return f'<div class="sb-status-bar">{left_html}<span>{html.escape(right)}</span></div>'


def _format_display_label(label: str, lang: str) -> str:
    loc = translate_sign(label, lang=lang)
    clean_orig = label.replace("_", " ")
    if loc and loc.upper() != clean_orig.upper():
        return f"{loc} ({clean_orig})"
    return loc


def _render_predictions(top_k, progress: float, lang: str) -> str:
    dwell_pct = int(max(0.0, min(1.0, progress)) * 100)
    parts = [
        '<div style="display:flex;justify-content:space-between;align-items:center;">'
        '<span class="sb-kicker" style="margin:0;">Hold to Commit</span>'
        f'<span style="font-family:JetBrains Mono,monospace;font-size:0.74rem;color:rgba(0,0,0,0.45);">{dwell_pct}%</span>'
        "</div>",
        f'<div class="sb-dwell-track"><div class="sb-dwell-fill" style="width:{dwell_pct}%"></div></div>',
    ]
    slots = list(top_k[:3]) if top_k else []
    while len(slots) < 3:
        slots.append(("—", 0.0))
    for lbl, prob in slots:
        shown = "—" if lbl == "—" else _format_display_label(str(lbl), lang)
        pct = max(0.0, min(100.0, prob * 100.0))
        parts.append(
            f'<div class="sb-pred-row">'
            f'<span class="sb-pred-label" title="{html.escape(shown)}">{html.escape(shown)}</span>'
            f'<div class="sb-pred-track"><div class="sb-pred-fill" style="width:{pct:.1f}%"></div></div>'
            f'<span class="sb-pred-pct">{pct:4.0f}%</span>'
            f"</div>"
        )
    return "".join(parts)


def _load_dynamic_word_list(labels_path: Path | None) -> list[str]:
    if not labels_path or not Path(labels_path).exists():
        return []
    try:
        with open(labels_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [str(w).replace("_", " ") for w in data] if isinstance(data, list) else []
    except Exception:
        return []


def _render_evaluation_tab() -> None:
    found_any = False
    for _, spec in config.SIGN_LANGUAGES.items():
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

            with st.container(border=True):
                st.markdown(
                    f'<div class="sb-kicker">{html.escape(kind)}</div>'
                    f'<div style="font-size:1.1rem;font-weight:600;color:#0A0A0A;margin-bottom:0.85rem;">'
                    f"{html.escape(spec['name'])}"
                    "</div>",
                    unsafe_allow_html=True,
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Test Accuracy", f"{metrics['test_accuracy'] * 100:.2f}%")
                c2.metric("Classes", metrics["num_classes"])
                c3.metric("Test Samples", metrics["test_samples"])
                lat = metrics.get("mean_inference_ms")
                c4.metric("Latency", f"{lat:.2f} ms" if lat is not None else "—")

                st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
                img_col1, img_col2 = st.columns(2, gap="medium")
                curves_path = config.RESULTS_DIR / f"{prefix}_curves.png"
                cm_path = config.RESULTS_DIR / f"{prefix}_confusion_matrix.png"
                if curves_path.exists():
                    img_col1.image(str(curves_path), caption="Training Curves", use_container_width=True)
                if cm_path.exists():
                    img_col2.image(str(cm_path), caption="Confusion Matrix", use_container_width=True)
            st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)

    if not found_any:
        st.info("No evaluation results yet. Train a model to generate metrics and plots.")


def _render_dataset_tab() -> None:
    found_any = False
    for _, spec in config.SIGN_LANGUAGES.items():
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
            found_any = True
            labels_file = spec.get("static_labels" if dir_key == "static_data" else "dynamic_labels")
            if labels_file and Path(labels_file).exists() and all(k.isdigit() for k in counts):
                with open(labels_file, "r", encoding="utf-8") as f:
                    lbl_list = json.load(f)
                if len(lbl_list) == len(counts):
                    counts = {lbl_list[i]: v for i, (_, v) in enumerate(sorted(counts.items()))}
            with st.container(border=True):
                st.markdown(
                    f'<div style="font-size:1.05rem;font-weight:600;color:#0A0A0A;margin-bottom:0.7rem;">'
                    f"{html.escape(heading)}"
                    "</div>",
                    unsafe_allow_html=True,
                )
                m1, m2 = st.columns(2)
                m1.metric("Classes", len(counts))
                m2.metric("Samples", sum(counts.values()))
                st.bar_chart(counts)
            st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)

    if not found_any:
        st.info("No local `.npy` dataset samples found in `data/`. Use `scripts/collect_data.py` to record samples.")


def render_workspace_page() -> None:
    """Render the main Live Studio, Evaluation, and Dataset workspace."""
    available_sign_langs = config.get_available_sign_languages()

    tab_live, tab_metrics, tab_data = st.tabs(["Live Studio", "Evaluation", "Dataset"])

    with tab_metrics:
        _render_evaluation_tab()

    with tab_data:
        _render_dataset_tab()

    with tab_live:
        if "sentence_builder" not in st.session_state:
            st.session_state.sentence_builder = SentenceBuilder()
        if "running" not in st.session_state:
            st.session_state.running = False

        # Page header row with live status pill (Kestrel-style title row)
        is_running = bool(st.session_state.running)
        badge_cls = "sb-badge sb-badge-live" if is_running else "sb-badge"
        badge_txt = "Live" if is_running else "Idle"
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.85rem;">'
            '<div style="display:flex;align-items:center;gap:0.65rem;">'
            '<h1 style="font-size:1.5rem;font-weight:600;letter-spacing:-0.025em;margin:0;color:#0A0A0A;">'
            "Live Studio"
            "</h1>"
            f'<span class="{badge_cls}"><span class="sb-badge-dot"></span>{badge_txt}</span>'
            "</div>"
            '<span style="font-size:0.8125rem;color:rgba(0,0,0,0.45);">Real-time hand tracking &amp; speech</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        # ── Configuration Card ─────────────────────────────────────────────
        with st.container(border=True):
            cfg1, cfg2, cfg3, cfg4 = st.columns([1.48, 1.08, 1.38, 0.88], gap="medium")

            sign_keys = list(available_sign_langs.keys())
            with cfg1:
                if sign_keys:
                    sign_lang = st.selectbox(
                        "Sign Language (From)",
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
                    st.selectbox("Sign Language (From)", ["Tracking Only"], disabled=True)

            lang_keys = list(SUPPORTED_LANGUAGES.keys())
            default_out = spec["default_output_lang"] if spec else "hi"
            default_idx = lang_keys.index(default_out) if default_out in lang_keys else 0
            with cfg2:
                lang = st.selectbox(
                    "Output Language (To)",
                    lang_keys,
                    index=default_idx,
                    format_func=lambda k: SUPPORTED_LANGUAGES[k],
                )

            available_modes = []
            if static_ok and dynamic_ok:
                available_modes.append("auto")
            if static_ok:
                available_modes.append("static")
            if dynamic_ok:
                available_modes.append("dynamic")
            if not available_modes:
                available_modes = ["track-only"]

            mode_labels = {
                "auto": "Words + Letters",
                "static": "Letters / Static",
                "dynamic": "Words / Dynamic",
                "track-only": "Tracking Preview",
            }
            with cfg3:
                mode = st.selectbox(
                    "Recognition Mode",
                    available_modes,
                    format_func=lambda m: mode_labels[m],
                )

            with cfg4:
                st.markdown("<div style='height:1.95rem;'></div>", unsafe_allow_html=True)
                auto_speak = st.checkbox("Auto-Speak", value=True)

        st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)

        # ── Main 2-Column Stage ────────────────────────────────────────────
        stage_col, inspector_col = st.columns([1.58, 1.0], gap="large")

        with stage_col:
            frame_placeholder = st.empty()

            # Camera transport & telemetry strip directly below video feed
            btn_col, stat_col = st.columns([0.85, 2.15], gap="small")
            with btn_col:
                if st.session_state.running:
                    if st.button("Stop Camera", key="stop_cam_btn", use_container_width=True):
                        st.session_state.running = False
                        st.rerun()
                else:
                    if st.button("Start Camera", key="start_cam_btn", type="primary", use_container_width=True):
                        st.session_state.running = True
                        st.rerun()
            with stat_col:
                status_placeholder = st.empty()

        with inspector_col:
            # Transcript card
            with st.container(border=True):
                st.markdown('<div class="sb-kicker" style="margin-bottom:0.2rem;">Transcript</div>', unsafe_allow_html=True)
                sentence_box = st.empty()
                sentence_box.markdown(
                    _render_transcript(st.session_state.sentence_builder.text),
                    unsafe_allow_html=True,
                )

                sb1, sb2 = st.columns(2, gap="small")
                if sb1.button("Space", key="btn_space", use_container_width=True):
                    st.session_state.sentence_builder.add_space()
                    sentence_box.markdown(
                        _render_transcript(st.session_state.sentence_builder.text),
                        unsafe_allow_html=True,
                    )
                if sb2.button("Delete", key="btn_del", use_container_width=True):
                    st.session_state.sentence_builder.backspace()
                    sentence_box.markdown(
                        _render_transcript(st.session_state.sentence_builder.text),
                        unsafe_allow_html=True,
                    )
                sb3, sb4 = st.columns(2, gap="small")
                if sb3.button("Clear", key="btn_clear", use_container_width=True):
                    st.session_state.sentence_builder.clear()
                    sentence_box.markdown(
                        _render_transcript(st.session_state.sentence_builder.text),
                        unsafe_allow_html=True,
                    )
                if sb4.button("Speak", key="btn_speak", type="primary", use_container_width=True):
                    st.session_state.speech_engine.speak(
                        st.session_state.sentence_builder.text, lang=lang
                    )

            st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)

            # Live recognition & dwell card
            with st.container(border=True):
                pred_placeholder = st.empty()
                pred_placeholder.markdown(_render_predictions([], 0.0, lang), unsafe_allow_html=True)

                if spec and dynamic_ok:
                    words = _load_dynamic_word_list(spec.get("dynamic_labels"))
                    if words:
                        chips = "".join(f'<span class="sb-word-chip">{html.escape(w)}</span>' for w in words)
                        st.markdown(
                            '<div style="border-top:1px solid #E5E5E5;margin-top:0.75rem;padding-top:0.65rem;">'
                            '<div class="sb-kicker" style="margin-bottom:0.25rem;">Trained Word Signs</div>'
                            f'<div class="sb-word-chips">{chips}</div>'
                            "</div>",
                            unsafe_allow_html=True,
                        )

            st.markdown('<div style="height:0.45rem;"></div>', unsafe_allow_html=True)
            with st.expander("Detection Settings"):
                conf_th = st.slider("Confidence Threshold", 0.40, 0.95, float(config.CONF_THRESHOLD), 0.05)
                dwell_s = st.slider("Hold to Commit (s)", 0.3, 1.5, float(config.DWELL_SECONDS), 0.1)
                cam_idx = st.number_input("Camera Index", min_value=0, max_value=5, value=config.CAMERA_INDEX)

        # ── Webcam Inference Loop ──────────────────────────────────────────
        if st.session_state.running:
            try:
                import cv2
                from src.models import load_trained_model
                from src.tracker import HandTracker
            except ImportError as exc:
                frame_placeholder.markdown(
                    _render_cam_empty(
                        "CV / ML dependencies not installed",
                        f"Missing package ({exc.name}). Install requirements.txt in a Python 3.10 environment to enable live webcam recognition.",
                    ),
                    unsafe_allow_html=True,
                )
                status_placeholder.markdown(
                    _render_status("Preview mode", f"Missing {exc.name}", active=False),
                    unsafe_allow_html=True,
                )
                st.session_state.running = False
                return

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
                frame_placeholder.markdown(
                    _render_cam_empty(
                        "Camera not found",
                        "Check your webcam connection or change Camera Index in Detection Settings.",
                    ),
                    unsafe_allow_html=True,
                )
                status_placeholder.markdown(
                    _render_status("Camera unavailable", "Check connection", active=False),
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
                                _render_status(
                                    left_status,
                                    f"{fps:4.1f} FPS | Hands: {det.hand_count}",
                                    active=True,
                                ),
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
                _render_cam_empty(
                    "Camera inactive",
                    "Click Start Camera below to begin live sign recognition.",
                ),
                unsafe_allow_html=True,
            )
            status_placeholder.markdown(
                _render_status("Idle", "Ready", active=False),
                unsafe_allow_html=True,
            )
