"""Clean white landing page adapted from 21st.dev Hero Section 01 (@clevision)."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

import config
from src.i18n import SUPPORTED_LANGUAGES


def _count_labels(path: Path | None) -> int:
    if not path or not Path(path).exists():
        return 0
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return len(data) if isinstance(data, list) else 0
    except Exception:
        return 0


def render_landing_page() -> None:
    """Render a centered, high-whitespace white hero with live repo specifications."""
    available = config.get_available_sign_languages()
    isl_spec = available.get("isl", {})
    static_count = _count_labels(isl_spec.get("static_labels"))
    dynamic_count = _count_labels(isl_spec.get("dynamic_labels"))
    active_models = ", ".join(spec["short"] for spec in available.values()) or "Tracking Only"
    lang_list = ", ".join(SUPPORTED_LANGUAGES.values())

    # Centered editorial hero (21st.dev @clevision Hero Section 01 layout)
    st.markdown(
        f"""
        <div class="sb-hero-wrap">
            <div class="sb-hero-pill">
                <span class="sb-hero-pill-tag">{html.escape(active_models)}</span>
                <span>Static signs &amp; {dynamic_count}-word dynamic recognition</span>
            </div>
            <h1 class="sb-hero-title">Sign language translated into text and speech, live.</h1>
            <p class="sb-hero-sub">
                Real-time webcam recognition for Indian Sign Language alphabets, digits,
                and multi-frame word gestures — smoothed into sentences and spoken across
                {len(SUPPORTED_LANGUAGES)} languages.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Centered CTA button pair
    _, c_cta1, c_cta2, _ = st.columns([1.45, 0.85, 0.75, 1.45], gap="small")
    with c_cta1:
        target = "app" if st.session_state.get("user") else "auth"
        if st.button("Open Translator", key="landing_open_btn", type="primary", use_container_width=True):
            st.session_state.page = target
            st.rerun()
    with c_cta2:
        if st.session_state.get("user"):
            if st.button("Live Studio", key="landing_studio_btn", use_container_width=True):
                st.session_state.page = "app"
                st.rerun()
        else:
            if st.button("Sign in", key="landing_signin_btn", use_container_width=True):
                st.session_state.page = "auth"
                st.rerun()

    # Unified 4-cell specification strip (real values from config.py & models/)
    st.markdown(
        f"""
        <div class="sb-spec-strip">
            <div class="sb-spec-cell">
                <div class="sb-spec-label">Feature Vector</div>
                <div class="sb-spec-value">{config.FEATURE_DIM}-D</div>
                <div class="sb-spec-note">2-hand wrist-normalized</div>
            </div>
            <div class="sb-spec-cell">
                <div class="sb-spec-label">ISL Static Signs</div>
                <div class="sb-spec-value">{static_count}</div>
                <div class="sb-spec-note">Alphabets &amp; digits</div>
            </div>
            <div class="sb-spec-cell">
                <div class="sb-spec-label">ISL Dynamic Words</div>
                <div class="sb-spec-value">{dynamic_count}</div>
                <div class="sb-spec-note">{config.SEQ_LEN}-frame GRU sequences</div>
            </div>
            <div class="sb-spec-cell">
                <div class="sb-spec-label">Output Languages</div>
                <div class="sb-spec-value">{len(SUPPORTED_LANGUAGES)}</div>
                <div class="sb-spec-note">Cached gTTS + pyttsx3</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clean 3-column pipeline overview (CSS grid guarantees equal heights)
    st.markdown(
        f"""
        <div class="sb-pipeline-grid">
            <div class="sb-card">
                <div class="sb-kicker">01 / Capture</div>
                <div class="sb-card-title">Normalized hand tracking</div>
                <p class="sb-card-desc">
                    MediaPipe extracts 21 landmarks per hand into a scale-invariant vector
                    so predictions stay steady across camera distances.
                </p>
            </div>
            <div class="sb-card">
                <div class="sb-kicker">02 / Recognize</div>
                <div class="sb-card-title">Letters &amp; word gestures</div>
                <p class="sb-card-desc">
                    A static MLP classifies held letters and digits, while a 1D-CNN + GRU
                    recognizes full word gestures automatically when motion is detected.
                </p>
            </div>
            <div class="sb-card">
                <div class="sb-kicker">03 / Speak</div>
                <div class="sb-card-title">Translation &amp; voice</div>
                <p class="sb-card-desc">
                    Dwell-time smoothing builds sentences and speaks them in
                    {html.escape(lang_list)} without blocking the video stream.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
