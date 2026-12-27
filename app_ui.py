"""Unified Streamlit entry point for SignBridge (Landing, Auth, and Translator Studio)."""

from __future__ import annotations

import streamlit as st

from src.speech import SpeechEngine
from src.ui.auth import render_auth_page
from src.ui.landing import render_landing_page
from src.ui.styles import inject_global_styles, render_navbar
from src.ui.workspace import render_workspace_page

st.set_page_config(
    page_title="SignBridge — Sign Language Translator",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "page" not in st.session_state:
    st.session_state.page = "landing"
if "user" not in st.session_state:
    st.session_state.user = None
if "running" not in st.session_state:
    st.session_state.running = False
if "speech_engine" not in st.session_state:
    st.session_state.speech_engine = SpeechEngine(enabled=True, default_lang="hi")

inject_global_styles()
render_navbar(st.session_state.page, st.session_state.user)

if st.session_state.page == "landing":
    render_landing_page()
elif st.session_state.page == "auth":
    render_auth_page()
else:
    render_workspace_page()
