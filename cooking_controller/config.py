from __future__ import annotations

import os
from dataclasses import dataclass

from . import constants as C

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    offline_demo: bool

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)


def _secret(name: str) -> str:
    try:
        import streamlit as st
        value = st.secrets.get(name, "")
        return str(value) if value else ""
    except Exception:
        return ""


def _truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    api_key = (
        os.environ.get("GROQ_API_KEY", "").strip()
        or _secret("GROQ_API_KEY").strip()
    )

    model = (
        os.environ.get("GROQ_MODEL", "").strip()
        or _secret("GROQ_MODEL").strip()
        or C.DEFAULT_GROQ_MODEL
    )

    offline = _truthy(
        os.environ.get("OFFLINE_DEMO_MODE", "")
        or _secret("OFFLINE_DEMO_MODE")
    )

    return Settings(
        api_key=api_key,
        model=model,
        offline_demo=offline
    )
