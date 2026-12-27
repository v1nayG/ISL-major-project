"""Clean white Sign In / Create Account card adapted from 21st.dev Sign In Form (@shadcnspace)."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from pathlib import Path
from typing import Dict, Optional, Tuple

import streamlit as st

import config

USERS_PATH = config.DATA_DIR / "users.json"


def _load_users(path: Path = USERS_PATH) -> Dict[str, dict]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_users(users: Dict[str, dict], path: Path = USERS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return salt.hex(), digest.hex()


def register_user(name: str, email: str, password: str, path: Path = USERS_PATH) -> Tuple[bool, str]:
    clean_name = name.strip()
    clean_email = email.strip().lower()
    if len(clean_name) < 2:
        return False, "Please enter your full name (at least 2 characters)."
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        return False, "Please enter a valid email address."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."

    users = _load_users(path)
    if clean_email in users:
        return False, "An account with this email already exists."

    salt_hex, digest_hex = _hash_password(password)
    users[clean_email] = {
        "name": clean_name,
        "email": clean_email,
        "salt": salt_hex,
        "password_hash": digest_hex,
    }
    _save_users(users, path)
    return True, "Account created."


def authenticate_user(email: str, password: str, path: Path = USERS_PATH) -> Optional[dict]:
    clean_email = email.strip().lower()
    users = _load_users(path)
    record = users.get(clean_email)
    if not record:
        return None
    _, candidate = _hash_password(password, salt_hex=record["salt"])
    if hmac.compare_digest(candidate, record["password_hash"]):
        return {"name": record["name"], "email": record["email"]}
    return None


def render_auth_page() -> None:
    """Render a centered single-column white card matching 21st.dev @shadcnspace Field 01."""
    st.markdown('<div style="height:1.1rem;"></div>', unsafe_allow_html=True)
    _, center_col, _ = st.columns([0.8, 1.5, 0.8])

    with center_col:
        # Native bordered container wraps the real Streamlit form widgets inside the white card
        with st.container(border=True):
            st.markdown(
                '<div class="sb-auth-head">'
                '<h1 class="sb-auth-title">Sign in to SignBridge</h1>'
                '<p class="sb-auth-sub">Enter your email below to access the studio.</p>'
                "</div>",
                unsafe_allow_html=True,
            )

            tab_signin, tab_signup = st.tabs(["Sign in", "Create account"])

            with tab_signin:
                with st.form("signin_form", clear_on_submit=False):
                    email = st.text_input("Email", placeholder="you@example.com")
                    password = st.text_input("Password", type="password", placeholder="Enter your password")
                    st.markdown('<div style="height:0.2rem;"></div>', unsafe_allow_html=True)
                    submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
                    if submitted:
                        user = authenticate_user(email, password)
                        if user:
                            st.session_state.user = user
                            st.session_state.page = "app"
                            st.rerun()
                        else:
                            st.error("Invalid email or password.")

            with tab_signup:
                with st.form("signup_form", clear_on_submit=False):
                    name = st.text_input("Full name", placeholder="Vinay G")
                    new_email = st.text_input("Email", placeholder="you@example.com")
                    new_pass = st.text_input("Password", type="password", placeholder="Minimum 6 characters")
                    confirm_pass = st.text_input("Confirm password", type="password", placeholder="Re-enter password")
                    st.markdown('<div style="height:0.2rem;"></div>', unsafe_allow_html=True)
                    created = st.form_submit_button("Create account", type="primary", use_container_width=True)
                    if created:
                        if new_pass != confirm_pass:
                            st.error("Passwords do not match.")
                        else:
                            ok, msg = register_user(name, new_email, new_pass)
                            if ok:
                                st.session_state.user = {"name": name.strip(), "email": new_email.strip().lower()}
                                st.session_state.page = "app"
                                st.rerun()
                            else:
                                st.error(msg)

            st.markdown('<div class="sb-divider-label">Or continue with</div>', unsafe_allow_html=True)
            if st.button("Continue as Guest", key="auth_guest_btn", use_container_width=True):
                st.session_state.user = {"name": "Guest", "email": "guest@local"}
                st.session_state.page = "app"
                st.rerun()
