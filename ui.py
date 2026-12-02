"""Shared presentation for the local Streamlit screens."""

from html import escape
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
ISSUER_LABELS = {'unknown': 'Not sure', 'kotak': 'Card issuer at kotak.com', 'other': 'Another bank'}


def page(title, description):
    stylesheet = "\n".join((ROOT / name).read_text(encoding="utf-8") for name in ("tokens.css", "ui.css"))
    st.html(f"<style>{stylesheet}</style>")
    st.html(
        '<header class="desk-masthead"><span class="desk-brand">'
        '<span class="desk-mark" aria-hidden="true"></span>ATM Desk</span>'
        '<span class="desk-scope">Synthetic cases</span></header>'
        f'<div class="desk-heading"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>'
    )


def section(title, detail=""):
    st.html(f'<div class="desk-section"><h2>{escape(title)}</h2><p>{escape(detail)}</p></div>')


def decision(title, message, meta):
    st.html(
        f'<div class="desk-decision" role="status"><h3>{escape(title)}</h3>'
        f'<p>{escape(message)}</p><p class="desk-meta">{escape(meta)}</p></div>'
    )


def evidence(text):
    st.html(f'<div class="desk-evidence"><strong>Source passage</strong><p>{escape(text)}</p></div>')


def footer():
    st.html('<footer class="desk-footer">ATM Desk · Training and evaluation workspace</footer>')
