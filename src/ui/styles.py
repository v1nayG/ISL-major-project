"""Unified pure-white design system adapted from 21st.dev & affectUI Clean tokens.

Sources adapted:
- 21st.dev Hero Section 01 (@clevision): flat white canvas, h-16 hairline navbar,
  centered announcement pill, bold balanced display headline, zero drop shadows.
- 21st.dev Sign In Form (@shadcnspace): centered bordered card (rounded-xl, 1px #e5e5e5),
  clean 36px inputs, #171717 primary submit, outline secondary actions.
- affectUI Clean (flohoeller/affectui): 0.5px hairline ring shadows, neutral ink hierarchy
  (0.88 / 0.61 / 0.45 / 0.30), semantic soft pills, recessed empty-state frame.
"""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

BRAND_MARK_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="24" height="24" rx="12" fill="#171717"/>'
    '<path d="M8.5 14.2V9.8M12 15.6V8.4M15.5 14.2V10.8" stroke="#FFFFFF" '
    'stroke-width="1.8" stroke-linecap="round"/>'
    "</svg>"
)

CAMERA_ICON_SVG = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect x="3" y="6.5" width="13" height="11" rx="2" stroke="currentColor" stroke-width="1.6"/>'
    '<path d="M16 10.2L20.5 7.7V16.3L16 13.8" stroke="currentColor" stroke-width="1.6" '
    'stroke-linejoin="round"/>'
    "</svg>"
)


def inject_global_styles() -> None:
    """Inject pure-white, hairline-bordered design tokens uniformly across all pages."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            /* 21st.dev @clevision / @shadcnspace + affectUI Clean tokens */
            --bg-canvas: #FFFFFF;
            --bg-surface: #FFFFFF;
            --bg-muted: #F5F5F5;
            --bg-recessed: rgba(0, 0, 0, 0.02);
            --border-hairline: #E5E5E5;
            --border-strong: rgba(0, 0, 0, 0.14);

            --ink-strong: #0A0A0A;
            --ink-primary: rgba(0, 0, 0, 0.88);
            --ink-secondary: rgba(0, 0, 0, 0.61);
            --ink-muted: rgba(0, 0, 0, 0.45);
            --ink-faint: rgba(0, 0, 0, 0.30);

            --btn-primary: #171717;
            --btn-primary-hover: #2E2E2E;
            --btn-on-primary: #FAFAFA;

            --accent-blue: #0060E2;
            --status-good-bg: #E2F3E8;
            --status-good-fg: #1F8A4C;
            --status-info-bg: rgba(0, 143, 245, 0.10);
            --status-info-fg: #006DCB;
            --status-danger-bg: rgba(240, 68, 56, 0.09);
            --status-danger-fg: #C4320A;

            /* affectUI Clean micro-hairline shadow (zero heavy drop shadows) */
            --shadow-hairline: 0 0 0 0.5px rgba(0, 0, 0, 0.06), 0 1px 1px -1px rgba(0, 0, 0, 0.08), 0 1px 2px 0 rgba(0, 0, 0, 0.04);
            --shadow-hairline-hover: 0 0 0 0.5px rgba(0, 0, 0, 0.12), 0 2px 6px -1px rgba(0, 0, 0, 0.06), 0 1px 2px 0 rgba(0, 0, 0, 0.04);
        }

        /* Hide Streamlit chrome */
        #MainMenu, footer, header[data-testid="stHeader"] {
            visibility: hidden;
            height: 0;
        }

        html, body, .stApp {
            background-color: var(--bg-canvas);
            color: var(--ink-primary);
            font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        h1, h2, h3, h4, p, label, span, div {
            font-family: 'Inter', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
        }

        /* Native bordered containers styled as affectUI Clean / shadcn cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline) !important;
            border-radius: 12px !important;
            box-shadow: var(--shadow-hairline);
            padding: 1rem 1.1rem 1.15rem 1.1rem !important;
        }

        /* Buttons — affectUI Clean + @shadcnspace Field 01 (Streamlit 1.32–1.69 selectors) */
        .stButton > button,
        .stFormSubmitButton > button,
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-secondaryFormSubmit"] {
            height: 36px;
            min-height: 36px;
            padding: 0 12px;
            border-radius: 7px;
            font-size: 0.84rem;
            font-weight: 500;
            white-space: nowrap;
            letter-spacing: -0.005em;
            border: 1px solid var(--border-hairline) !important;
            background-color: var(--bg-surface) !important;
            color: var(--ink-primary) !important;
            box-shadow: var(--shadow-hairline);
            transition: background-color 0.14s ease, border-color 0.14s ease, box-shadow 0.14s ease;
        }

        .stButton > button:hover,
        .stFormSubmitButton > button:hover,
        button[data-testid="stBaseButton-secondary"]:hover,
        button[data-testid="stBaseButton-secondaryFormSubmit"]:hover {
            background-color: var(--bg-muted) !important;
            border-color: var(--border-strong) !important;
            color: var(--ink-strong) !important;
            box-shadow: var(--shadow-hairline-hover);
        }

        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primaryFormSubmit"],
        button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primaryFormSubmit"] {
            background-color: var(--btn-primary) !important;
            border-color: var(--btn-primary) !important;
            color: var(--btn-on-primary) !important;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
        }

        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background-color: var(--btn-primary-hover) !important;
            border-color: var(--btn-primary-hover) !important;
            color: #FFFFFF !important;
        }

        /* Clean 36px inputs, password eye button & selectboxes */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"],
        .stTextInput > div > div,
        .stNumberInput > div > div {
            background-color: var(--bg-surface) !important;
            color: var(--ink-primary) !important;
        }

        div[data-baseweb="select"] > div,
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input {
            min-height: 36px;
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 7px;
            color: var(--ink-primary) !important;
            font-size: 0.855rem;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
        }

        .stTextInput input::placeholder,
        .stNumberInput input::placeholder {
            color: #737373 !important;
            opacity: 1 !important;
        }

        /* Password eye icon button */
        .stTextInput button[aria-label*="password"],
        .stTextInput div[data-baseweb="base-input"] button {
            background-color: transparent !important;
            color: #525252 !important;
            border: none !important;
            box-shadow: none !important;
        }

        div[data-baseweb="select"] > div:focus-within,
        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus {
            border-color: #171717 !important;
            box-shadow: 0 0 0 1px #171717 !important;
        }

        .stSelectbox label,
        .stTextInput label,
        .stNumberInput label,
        .stSlider label,
        .stCheckbox label,
        .stCheckbox label span {
            font-size: 0.8125rem !important;
            font-weight: 500 !important;
            color: #404040 !important;
            margin-bottom: 0.25rem;
        }

        /* Underline Tabs — Kestrel / shadcn minimal style */
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.5rem;
            border-bottom: 1px solid var(--border-hairline);
            margin-bottom: 1.25rem;
            background: transparent;
        }

        .stTabs [data-baseweb="tab"] {
            padding: 0.55rem 0;
            font-size: 0.875rem;
            font-weight: 500;
            color: #737373 !important;
            background: transparent !important;
            border: none;
            border-bottom: 2px solid transparent;
        }

        .stTabs [data-baseweb="tab"] p {
            color: inherit !important;
        }

        .stTabs [data-baseweb="tab"]:hover {
            color: #171717 !important;
        }

        .stTabs [aria-selected="true"] {
            color: #0A0A0A !important;
            font-weight: 600 !important;
            border-bottom: 2px solid #0A0A0A !important;
        }

        /* Remove Streamlit's default red tab highlight bar */
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: #0A0A0A !important;
        }

        /* Metric label contrast */
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] p {
            font-size: 0.78rem !important;
            color: #525252 !important;
        }

        /* Forms — strip redundant inner border since outer container provides the card */
        div[data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            background: transparent !important;
        }

        /* Expanders */
        details[data-testid="stExpander"],
        .streamlit-expanderHeader {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 9px;
            font-size: 0.84rem;
            font-weight: 500;
            color: var(--ink-primary);
        }

        /* Metric tiles */
        div[data-testid="stMetric"] {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: var(--shadow-hairline);
        }

        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            color: var(--ink-secondary);
        }

        div[data-testid="stMetricValue"] {
            font-size: 1.45rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--ink-strong);
            font-variant-numeric: tabular-nums;
        }

        /* Navbar */
        .sb-brand {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            height: 36px;
        }

        .sb-brand-name {
            font-size: 1rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: var(--ink-strong);
        }

        .sb-nav-divider {
            border-bottom: 1px solid var(--border-hairline);
            margin: 0.65rem 0 1.4rem 0;
        }

        /* affectUI Clean badge */
        .sb-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            height: 22px;
            padding: 0 8px;
            border-radius: 9999px;
            font-size: 0.74rem;
            font-weight: 500;
            line-height: 1;
            background: rgba(0, 0, 0, 0.05);
            color: var(--ink-secondary);
        }

        .sb-badge-live {
            background: var(--status-good-bg);
            color: var(--status-good-fg);
        }

        .sb-badge-dot {
            width: 6px;
            height: 6px;
            border-radius: 9999px;
            background: currentColor;
        }

        /* 21st.dev @clevision Hero 01 announcement pill */
        .sb-hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.55rem;
            background: var(--bg-muted);
            border: 1px solid var(--border-hairline);
            border-radius: 9999px;
            padding: 4px 12px 4px 5px;
            font-size: 0.8rem;
            color: var(--ink-secondary);
            margin-bottom: 1.35rem;
        }

        .sb-hero-pill-tag {
            background: var(--btn-primary);
            color: var(--btn-on-primary);
            border-radius: 9999px;
            padding: 3px 9px;
            font-size: 0.72rem;
            font-weight: 500;
            letter-spacing: 0.01em;
        }

        .sb-hero-wrap {
            text-align: center;
            max-width: 720px;
            margin: 1.6rem auto 1.4rem auto;
        }

        .sb-hero-title {
            font-size: 2.95rem;
            font-weight: 700;
            letter-spacing: -0.035em;
            line-height: 1.14;
            color: var(--ink-strong);
            margin: 0 0 1rem 0;
        }

        .sb-hero-sub {
            font-size: 1.02rem;
            line-height: 1.6;
            color: var(--ink-secondary);
            max-width: 560px;
            margin: 0 auto 0.25rem auto;
        }

        /* Hide Streamlit heading anchor link icons */
        [data-testid="stHeaderActionElements"],
        a.header-anchor {
            display: none !important;
        }

        /* Minimalist cards */
        .sb-pipeline-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            align-items: stretch;
        }

        .sb-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            box-shadow: var(--shadow-hairline);
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
        }

        .sb-kicker {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.7rem;
            font-weight: 500;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--ink-muted);
            margin-bottom: 0.45rem;
        }

        .sb-card-title {
            font-size: 0.96rem;
            font-weight: 600;
            letter-spacing: -0.01em;
            color: var(--ink-strong);
            margin-bottom: 0.35rem;
        }

        .sb-card-desc {
            font-size: 0.855rem;
            line-height: 1.55;
            color: var(--ink-secondary);
            margin: 0;
        }

        .sb-spec-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            border: 1px solid var(--border-hairline);
            border-radius: 12px;
            background: var(--bg-surface);
            box-shadow: var(--shadow-hairline);
            overflow: hidden;
            margin: 2rem 0 1.75rem 0;
        }

        .sb-spec-cell {
            padding: 1.1rem 1.25rem;
            border-right: 1px solid var(--border-hairline);
        }

        .sb-spec-cell:last-child {
            border-right: none;
        }

        .sb-spec-label {
            font-size: 0.76rem;
            color: var(--ink-muted);
            margin-bottom: 0.28rem;
        }

        .sb-spec-value {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 1.25rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--ink-strong);
            font-variant-numeric: tabular-nums;
        }

        .sb-spec-note {
            font-size: 0.76rem;
            color: var(--ink-secondary);
            margin-top: 0.15rem;
        }

        /* Auth page heading */
        .sb-auth-head {
            margin-bottom: 1.1rem;
        }

        .sb-auth-title {
            font-size: clamp(1.05rem, 1.5vw, 1.3rem);
            font-weight: 600;
            letter-spacing: -0.025em;
            color: var(--ink-strong);
            margin: 0 0 0.3rem 0;
            white-space: nowrap;
        }

        .sb-auth-sub {
            font-size: 0.875rem;
            color: var(--ink-secondary);
            margin: 0;
        }

        .sb-divider-label {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            color: var(--ink-muted);
            font-size: 0.75rem;
            margin: 0.85rem 0 0.65rem 0;
        }

        .sb-divider-label::before,
        .sb-divider-label::after {
            content: "";
            flex: 1;
            height: 1px;
            background: var(--border-hairline);
        }

        /* affectUI Clean Empty State for Camera Viewport */
        .sb-cam-empty {
            aspect-ratio: 4 / 3;
            border-radius: 12px;
            background: var(--bg-recessed);
            box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.06);
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 2rem;
            margin-bottom: 0.7rem;
        }

        .sb-cam-icon-tile {
            width: 42px;
            height: 42px;
            border-radius: 11px;
            background: rgba(0, 0, 0, 0.04);
            color: var(--ink-muted);
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.85rem;
        }

        .sb-cam-title {
            font-size: 0.9rem;
            font-weight: 500;
            color: var(--ink-strong);
            margin: 0 0 0.2rem 0;
        }

        .sb-cam-text {
            font-size: 0.8125rem;
            color: var(--ink-muted);
            max-width: 300px;
            margin: 0;
            line-height: 1.45;
        }

        /* Status bar under webcam */
        .sb-status-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            height: 36px;
            padding: 0 12px;
            border-radius: 7px;
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.78rem;
            font-variant-numeric: tabular-nums;
            color: var(--ink-secondary);
        }

        .sb-status-live {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            color: var(--status-good-fg);
            font-weight: 600;
        }

        .sb-status-dot {
            width: 6px;
            height: 6px;
            border-radius: 9999px;
            background: currentColor;
        }

        /* Transcript well */
        .sb-transcript {
            background: var(--bg-recessed);
            border: 1px solid var(--border-hairline);
            border-radius: 8px;
            padding: 0.9rem 1rem;
            min-height: 112px;
            font-size: 1.15rem;
            font-weight: 500;
            line-height: 1.5;
            color: var(--ink-strong);
            margin: 0.35rem 0 0.7rem 0;
            word-break: break-word;
        }

        .sb-placeholder {
            color: var(--ink-faint);
            font-weight: 400;
            font-size: 0.875rem;
        }

        /* Dwell bar & top predictions */
        .sb-dwell-track {
            width: 100%;
            height: 5px;
            border-radius: 9999px;
            background: rgba(0, 0, 0, 0.06);
            overflow: hidden;
            margin: 0.35rem 0 0.85rem 0;
        }

        .sb-dwell-fill {
            height: 100%;
            background: var(--ink-strong);
            transition: width 0.08s linear;
        }

        .sb-pred-row {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin-bottom: 0.52rem;
            font-size: 0.8125rem;
            font-variant-numeric: tabular-nums;
        }

        .sb-pred-label {
            width: 124px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-weight: 500;
            color: var(--ink-primary);
        }

        .sb-pred-track {
            flex: 1;
            height: 6px;
            border-radius: 9999px;
            background: rgba(0, 0, 0, 0.06);
            overflow: hidden;
        }

        .sb-pred-fill {
            height: 100%;
            border-radius: 9999px;
            background: var(--accent-blue);
        }

        .sb-pred-pct {
            width: 40px;
            text-align: right;
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.78rem;
            color: var(--ink-secondary);
        }

        /* Word sign chips */
        .sb-word-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-top: 0.35rem;
            padding-bottom: 0.35rem;
        }

        .sb-word-chip {
            font-family: 'JetBrains Mono', ui-monospace, monospace;
            font-size: 0.71rem;
            color: var(--ink-secondary);
            background: var(--bg-muted);
            border: 1px solid var(--border-hairline);
            border-radius: 5px;
            padding: 2px 7px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_navbar(current_page: str, user: Optional[dict]) -> None:
    """Render a consistent 21st.dev @clevision-style flat hairline navbar across all pages."""
    left_col, right_col = st.columns([1.4, 1.0])
    with left_col:
        tag = "Studio" if current_page == "app" else "ISL Recognition"
        st.markdown(
            f'<div class="sb-brand">'
            f"{BRAND_MARK_SVG}"
            f'<span class="sb-brand-name">SignBridge</span>'
            f'<span class="sb-badge">{html.escape(tag)}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    with right_col:
        if current_page == "landing":
            _, b2, b3 = st.columns([0.55, 0.95, 1.25], gap="small")
            if user:
                with b2:
                    if st.button("Sign out", key="nav_logout_landing", use_container_width=True):
                        st.session_state.user = None
                        st.rerun()
                with b3:
                    if st.button("Open Studio", key="nav_open_studio", type="primary", use_container_width=True):
                        st.session_state.page = "app"
                        st.rerun()
            else:
                with b2:
                    if st.button("Sign in", key="nav_signin_landing", use_container_width=True):
                        st.session_state.page = "auth"
                        st.rerun()
                with b3:
                    if st.button("Open Studio", key="nav_launch_landing", type="primary", use_container_width=True):
                        st.session_state.page = "auth"
                        st.rerun()

        elif current_page == "auth":
            _, b2 = st.columns([1.3, 1.0])
            with b2:
                if st.button("Back to Home", key="nav_back_home", use_container_width=True):
                    st.session_state.page = "landing"
                    st.rerun()

        elif current_page == "app":
            name = user["name"] if user else "Guest"
            u_col, h_col, o_col = st.columns([1.3, 0.8, 0.9], gap="small")
            with u_col:
                st.markdown(
                    f'<div style="display:flex;align-items:center;justify-content:flex-end;height:36px;">'
                    f'<span class="sb-badge">{html.escape(name)}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with h_col:
                if st.button("Home", key="nav_home_app", use_container_width=True):
                    st.session_state.running = False
                    st.session_state.page = "landing"
                    st.rerun()
            with o_col:
                label = "Sign out" if user else "Sign in"
                if st.button(label, key="nav_auth_app", use_container_width=True):
                    st.session_state.running = False
                    st.session_state.user = None
                    st.session_state.page = "auth"
                    st.rerun()

    st.markdown('<div class="sb-nav-divider"></div>', unsafe_allow_html=True)
