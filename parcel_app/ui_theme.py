"""Hệ thống thiết kế 'ScanBox Atelier' — Dieter Rams × văn phòng phẩm Nhật × tem phiếu bưu chính."""
from __future__ import annotations

import html
import math
from typing import Any

import streamlit as st

from cartons import CartonRecommendation

PALETTE = {
    "canvas": "#F6F3EC",
    "surface": "#ECE7DC",
    "card": "#FFFEFB",
    "border": "#DDD6C7",
    "border_strong": "#C7BEAD",
    "ink": "#1B1A17",
    "muted": "#6B665D",
    "accent": "#C2412D",
    "accent_hover": "#A53523",
    "pine": "#285943",
    "pine_bg": "#EAF2ED",
    "amber": "#B4691E",
    "amber_bg": "#FBF3E6",
    "danger_bg": "#FCEEEB",
}

# Bộ icon SVG nét mảnh 1.5px đồng bộ — thay thế hoàn toàn emoji
ICONS: dict[str, str] = {
    "box": (
        '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/>'
        '<path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>'
    ),
    "ruler": (
        '<path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.4 2.4 0 0 1 0-3.4l2.6-2.6a2.4 2.4 0 0 1 3.4 0Z"/>'
        '<path d="m14.5 12.5 2-2"/><path d="m11.5 9.5 2-2"/><path d="m8.5 6.5 2-2"/><path d="m17.5 15.5 2-2"/>'
    ),
    "camera": (
        '<path d="M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3Z"/>'
        '<circle cx="12" cy="13" r="3"/>'
    ),
    "image": (
        '<rect width="18" height="18" x="3" y="3" rx="2"/>'
        '<circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>'
    ),
    "layers": (
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
        '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
    ),
    "table": (
        '<rect width="18" height="18" x="3" y="3" rx="2"/>'
        '<path d="M3 9h18"/><path d="M3 15h18"/><path d="M9 9v12"/>'
    ),
    "sliders": (
        '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/>'
        '<line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/>'
        '<line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/>'
        '<line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/>'
        '<line x1="16" x2="16" y1="18" y2="22"/>'
    ),
    "copy": (
        '<rect width="14" height="14" x="8" y="8" rx="2"/>'
        '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>'
    ),
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "printer": (
        '<path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/>'
        '<path d="M6 9V3a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v6"/>'
        '<rect width="12" height="8" x="6" y="14" rx="1"/>'
    ),
    "download": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>'
    ),
    "trash": (
        '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/>'
        '<path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>'
    ),
    "refresh": (
        '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/>'
        '<path d="M21 3v5h-5"/>'
        '<path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/>'
        '<path d="M3 21v-5h5"/>'
    ),
    "target": (
        '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/>'
        '<line x1="12" x2="12" y1="2" y2="5"/><line x1="12" x2="12" y1="19" y2="22"/>'
        '<line x1="2" x2="5" y1="12" y2="12"/><line x1="19" x2="22" y1="12" y2="12"/>'
    ),
    "crop": (
        '<path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M18 22V8a2 2 0 0 0-2-2H2"/>'
    ),
    "alert": (
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<line x1="12" x2="12" y1="9" y2="13"/><line x1="12" x2="12.01" y1="17" y2="17"/>'
    ),
    "shield": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "qr": (
        '<rect width="5" height="5" x="3" y="3" rx="1"/><rect width="5" height="5" x="16" y="3" rx="1"/>'
        '<rect width="5" height="5" x="3" y="16" rx="1"/>'
        '<path d="M21 16h-3a2 2 0 0 0-2 2v3"/><path d="M21 21v.01"/><path d="M12 7v3a2 2 0 0 1-2 2H7"/>'
        '<path d="M3 12h.01"/><path d="M12 3h.01"/><path d="M12 16v.01"/><path d="M16 12h1"/><path d="M21 12v.01"/>'
    ),
    "volume": (
        '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>'
        '<path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>'
    ),
}


def svg_icon(name: str, size: int = 16, color: str = "currentColor", cls: str = "") -> str:
    body = ICONS.get(name, ICONS["box"])
    class_attr = f' class="{html.escape(cls, quote=True)}"' if cls else ""
    return (
        f'<svg{class_attr} xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{html.escape(color, quote=True)}" '
        f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" '
        f'style="display:inline-block;vertical-align:-2px;flex-shrink:0">{body}</svg>'
    )


def inject_atelier_theme() -> None:
    """Chèn Google Fonts và CSS chuẩn ScanBox Atelier cho toàn ứng dụng Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,400&display=swap');

        :root {
            --sb-canvas: #F6F3EC;
            --sb-surface: #ECE7DC;
            --sb-card: #FFFEFB;
            --sb-border: #DDD6C7;
            --sb-border-strong: #C7BEAD;
            --sb-ink: #1B1A17;
            --sb-muted: #6B665D;
            --sb-accent: #C2412D;
            --sb-accent-hover: #A53523;
            --sb-pine: #285943;
            --sb-pine-bg: #EAF2ED;
            --sb-amber: #B4691E;
            --sb-amber-bg: #FBF3E6;
            --sb-danger-bg: #FCEEEB;
            --sb-font-serif: 'Newsreader', Georgia, 'Times New Roman', serif;
            --sb-font-sans: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --sb-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--sb-font-sans) !important;
            color: var(--sb-ink) !important;
            background-color: var(--sb-canvas) !important;
        }

        /* Ẩn chrome mặc định thừa của Streamlit */
        [data-testid="stDecoration"] { display: none !important; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stDeployButton"],
        .stAppDeployButton,
        [data-testid="stToolbarActions"] { display: none !important; }
        header[data-testid="stHeader"] {
            background: rgba(246, 243, 236, 0.92) !important;
            border-bottom: 1px solid var(--sb-border) !important;
        }

        .block-container {
            padding-top: 2.6rem !important;
            padding-bottom: 3rem !important;
            max-width: 1360px !important;
        }

        /* Sidebar giấy kraft ấm */
        section[data-testid="stSidebar"] {
            background-color: var(--sb-surface) !important;
            border-right: 1px solid var(--sb-border) !important;
        }
        section[data-testid="stSidebar"] > div {
            padding-top: 1.25rem !important;
        }
        section[data-testid="stSidebar"] .stRadio > label,
        section[data-testid="stSidebar"] .stNumberInput > label,
        section[data-testid="stSidebar"] .stSelectbox > label {
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            color: var(--sb-ink) !important;
            letter-spacing: 0.01em;
        }

        /* Preset radio dạng thẻ mảnh */
        section[data-testid="stSidebar"] [role="radiogroup"] {
            gap: 6px !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] > label {
            background: var(--sb-card) !important;
            border: 1px solid var(--sb-border) !important;
            border-radius: 6px !important;
            padding: 9px 11px !important;
            margin: 0 !important;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] > label:hover {
            border-color: var(--sb-border-strong) !important;
            background: #FAF8F2 !important;
        }
        section[data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) {
            border-color: var(--sb-accent) !important;
            background: #FFFDFB !important;
            box-shadow: inset 3px 0 0 var(--sb-accent);
        }

        /* Headings editorial */
        h1, h2, h3 {
            font-family: var(--sb-font-serif) !important;
            color: var(--sb-ink) !important;
            letter-spacing: -0.015em;
        }

        /* Masthead */
        .sb-masthead {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid var(--sb-border);
            flex-wrap: wrap;
        }
        .sb-brand-eyebrow {
            font-family: var(--sb-font-mono);
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: var(--sb-muted);
            display: flex;
            align-items: center;
            gap: 7px;
            margin-bottom: 4px;
        }
        .sb-brand-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--sb-accent);
            display: inline-block;
        }
        .sb-brand-title {
            font-family: var(--sb-font-serif);
            font-size: clamp(1.75rem, 2.5vw, 2.2rem);
            font-weight: 600;
            line-height: 1.1;
            margin: 0;
            color: var(--sb-ink);
        }
        .sb-brand-sub {
            font-size: 0.88rem;
            color: var(--sb-muted);
            margin: 5px 0 0;
        }
        .sb-masthead-meta {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .sb-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 10px;
            border-radius: 4px;
            border: 1px solid var(--sb-border);
            background: var(--sb-card);
            font-family: var(--sb-font-mono);
            font-size: 0.76rem;
            color: var(--sb-ink);
            font-variant-numeric: tabular-nums;
        }
        .sb-pill-pine {
            border-color: #BDD5C8;
            background: var(--sb-pine-bg);
            color: var(--sb-pine);
        }

        /* Sidebar section header */
        .sb-side-kicker {
            font-family: var(--sb-font-mono);
            font-size: 0.7rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: var(--sb-muted);
            margin: 0 0 8px;
            padding-bottom: 5px;
            border-bottom: 1px solid var(--sb-border);
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .sb-side-brand {
            font-family: var(--sb-font-serif);
            font-size: 1.25rem;
            font-weight: 600;
            color: var(--sb-ink);
            margin: 0 0 2px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .sb-side-note {
            font-size: 0.78rem;
            color: var(--sb-muted);
            margin: 0 0 14px;
        }

        /* Tabs kiểu sổ tay lưu trữ */
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px !important;
            border-bottom: 1px solid var(--sb-border) !important;
            background: transparent !important;
            padding-bottom: 0 !important;
        }
        .stTabs [data-baseweb="tab"] {
            height: 42px !important;
            padding: 0 2px 10px 2px !important;
            font-family: var(--sb-font-sans) !important;
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: var(--sb-muted) !important;
            background: transparent !important;
            border: none !important;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: var(--sb-ink) !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--sb-ink) !important;
            font-weight: 600 !important;
        }
        .stTabs [data-baseweb="tab-highlight"] {
            background-color: var(--sb-accent) !important;
            height: 2px !important;
        }

        /* Buttons — 1 CTA chính đỏ dấu triện, còn lại viền mảnh */
        .stButton > button, .stDownloadButton > button {
            border-radius: 6px !important;
            font-family: var(--sb-font-sans) !important;
            font-weight: 500 !important;
            font-size: 0.87rem !important;
            padding: 0.5rem 0.95rem !important;
            border: 1px solid var(--sb-border-strong) !important;
            background: var(--sb-card) !important;
            color: var(--sb-ink) !important;
            box-shadow: none !important;
            transition: background-color 0.14s ease, border-color 0.14s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: #F1ECE0 !important;
            border-color: var(--sb-ink) !important;
            color: var(--sb-ink) !important;
        }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
            background: var(--sb-accent) !important;
            border-color: var(--sb-accent) !important;
            color: #FFFEFB !important;
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
            background: var(--sb-accent-hover) !important;
            border-color: var(--sb-accent-hover) !important;
            color: #FFFEFB !important;
        }
        .stButton > button:disabled {
            opacity: 0.55 !important;
        }

        /* File uploader khay giấy */
        [data-testid="stFileUploaderDropzone"] {
            background: var(--sb-card) !important;
            border: 1px dashed var(--sb-border-strong) !important;
            border-radius: 8px !important;
            padding: 18px 20px !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--sb-accent) !important;
        }

        /* Inputs & selects */
        input, textarea, [data-baseweb="select"] > div {
            background-color: var(--sb-card) !important;
            border-color: var(--sb-border) !important;
            border-radius: 6px !important;
            color: var(--sb-ink) !important;
        }
        [data-testid="stExpander"] {
            background: var(--sb-card) !important;
            border: 1px solid var(--sb-border) !important;
            border-radius: 6px !important;
        }
        [data-testid="stExpander"] details summary {
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }

        /* Metrics chống cắt chữ + tabular-nums */
        [data-testid="stMetric"] {
            background: var(--sb-card);
            border: 1px solid var(--sb-border);
            border-radius: 6px;
            padding: 12px 14px !important;
            overflow: visible !important;
            min-width: 0;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.76rem !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--sb-muted) !important;
            white-space: normal !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            font-family: var(--sb-font-mono) !important;
            font-variant-numeric: tabular-nums !important;
            font-size: clamp(1.15rem, 1.6vw, 1.55rem) !important;
            font-weight: 600 !important;
            color: var(--sb-ink) !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            line-height: 1.2 !important;
        }

        /* DataFrame / DataEditor */
        [data-testid="stDataFrame"], [data-testid="stDataEditor"] {
            border: 1px solid var(--sb-border) !important;
            border-radius: 6px !important;
            overflow: hidden;
            background: var(--sb-card) !important;
        }

        /* Phiếu Đo Bưu Kiện (Parcel Spec Slip) */
        .sb-slip {
            background: var(--sb-card);
            border: 1px solid var(--sb-border);
            border-radius: 6px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }
        .sb-slip-head {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-start;
            gap: 8px 10px;
            padding-bottom: 12px;
            border-bottom: 1px dashed var(--sb-border-strong);
        }
        .sb-slip-kicker {
            font-family: var(--sb-font-mono);
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: var(--sb-muted);
        }
        .sb-slip-name {
            font-family: var(--sb-font-serif);
            font-size: 1.12rem;
            font-weight: 600;
            color: var(--sb-ink);
            margin-top: 2px;
            word-break: break-word;
        }
        .sb-badge {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 9px;
            border-radius: 4px;
            font-family: var(--sb-font-mono);
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
            border: 1px solid transparent;
        }
        .sb-badge-good {
            background: var(--sb-pine-bg);
            color: var(--sb-pine);
            border-color: #BDD5C8;
        }
        .sb-badge-fair {
            background: var(--sb-amber-bg);
            color: var(--sb-amber);
            border-color: #E7CCA6;
        }
        .sb-badge-poor {
            background: var(--sb-danger-bg);
            color: var(--sb-accent);
            border-color: #E7BEB7;
        }
        .sb-slip-body {
            display: flex;
            flex-direction: column;
            gap: 14px;
            padding: 16px 0;
            border-bottom: 1px dashed var(--sb-border-strong);
        }
        .sb-slip-visual-row {
            display: grid;
            grid-template-columns: 128px minmax(0, 1fr);
            gap: 12px;
            align-items: stretch;
        }
        @media (max-width: 1040px) {
            .sb-slip-visual-row {
                grid-template-columns: 1fr;
            }
        }
        .sb-iso-frame {
            background: #FAF8F3;
            border: 1px solid var(--sb-border);
            border-radius: 4px;
            padding: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .sb-iso-frame svg {
            max-width: 100%;
            height: auto;
        }
        .sb-dim-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px 16px;
        }
        .sb-dim-grid.has-h {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .sb-dim-label {
            font-family: var(--sb-font-mono);
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--sb-muted);
        }
        .sb-dim-val {
            font-family: var(--sb-font-mono);
            font-variant-numeric: tabular-nums;
            font-size: clamp(1.3rem, 1.75vw, 1.7rem);
            font-weight: 600;
            color: var(--sb-ink);
            line-height: 1.15;
            white-space: nowrap;
        }
        .sb-dim-unit {
            font-size: 0.82rem;
            font-weight: 400;
            color: var(--sb-muted);
            margin-left: 2px;
        }
        .sb-carton-box {
            margin-top: 0;
            padding: 10px 12px;
            background: #F6F3EC;
            border: 1px solid var(--sb-border);
            border-radius: 4px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 5px;
        }
        .sb-carton-tier {
            display: inline-block;
            font-family: var(--sb-font-mono);
            font-weight: 600;
            font-size: 0.78rem;
            padding: 2px 7px;
            border-radius: 3px;
            background: var(--sb-ink);
            color: #FFFEFB;
            margin-right: 6px;
        }
        .sb-carton-tier.oversize {
            background: var(--sb-accent);
        }
        .sb-slip-foot {
            padding-top: 11px;
            display: flex;
            flex-wrap: wrap;
            gap: 6px 14px;
            font-family: var(--sb-font-mono);
            font-size: 0.73rem;
            color: var(--sb-muted);
        }
        .sb-warn-strip {
            margin-top: 10px;
            padding: 9px 12px;
            background: var(--sb-amber-bg);
            border: 1px solid #E7CCA6;
            border-left: 3px solid var(--sb-amber);
            border-radius: 4px;
            font-size: 0.82rem;
            color: #6E3F0F;
        }
        .sb-demo-head {
            font-family: var(--sb-font-mono);
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--sb-muted);
            margin: 14px 0 8px;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .sb-demo-card {
            background: var(--sb-card);
            border: 1px solid var(--sb-border);
            border-radius: 6px;
            padding: 8px;
            margin-bottom: 6px;
        }
        .sb-demo-caption {
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--sb-ink);
            margin: 6px 0 1px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .sb-demo-sub {
            font-family: var(--sb-font-mono);
            font-size: 0.7rem;
            color: var(--sb-muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            line-height: 1.4;
            min-height: 1.4em;
            margin-bottom: 6px;
        }
        .sb-inspector-card {
            background: var(--sb-card);
            border: 1px solid var(--sb-border);
            border-radius: 6px;
            padding: 14px;
        }
        .sb-section-label {
            font-family: var(--sb-font-mono);
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--sb-muted);
            margin: 0 0 8px;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def isometric_box_svg(
    length_cm: float,
    width_cm: float,
    height_cm: float | None = None,
    svg_width: int = 136,
    svg_height: int = 112,
) -> str:
    """Sinh hình vẽ hộp 3D đẳng giác SVG tự co giãn theo đúng tỉ lệ D : R : C."""
    l_val = max(1.0, float(length_cm))
    w_val = max(1.0, float(width_cm))
    has_h = height_cm is not None and math.isfinite(float(height_cm)) and float(height_cm) > 0
    h_val = float(height_cm) if has_h else max(3.0, min(l_val, w_val) * 0.42)

    # Giới hạn tỉ lệ hình ảnh để hộp siêu dẹt/siêu dài vẫn dễ nhìn
    max_dim = max(l_val, w_val, h_val)
    nl = max(0.24, l_val / max_dim)
    nw = max(0.22, w_val / max_dim)
    nh = max(0.18, min(1.0, h_val / max_dim))

    cos30 = 0.8660254
    sin30 = 0.5

    def proj(x: float, y: float, z: float) -> tuple[float, float]:
        # x dọc theo chiều dài (phải-dưới), y dọc theo chiều rộng (trái-dưới), z hướng lên
        return ((x - y) * cos30, (x + y) * sin30 - z)

    verts = {
        "b0": proj(0, 0, 0),
        "b1": proj(nl, 0, 0),
        "b2": proj(nl, nw, 0),
        "b3": proj(0, nw, 0),
        "t0": proj(0, 0, nh),
        "t1": proj(nl, 0, nh),
        "t2": proj(nl, nw, nh),
        "t3": proj(0, nw, nh),
    }
    xs = [p[0] for p in verts.values()]
    ys = [p[1] for p in verts.values()]
    pad_x, pad_y = 18.0, 16.0
    span_x = max(max(xs) - min(xs), 1e-4)
    span_y = max(max(ys) - min(ys), 1e-4)
    scale = min((svg_width - 2 * pad_x) / span_x, (svg_height - 2 * pad_y) / span_y)
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0

    def tx(p: tuple[float, float]) -> tuple[float, float]:
        return (svg_width / 2.0 + (p[0] - cx) * scale, svg_height / 2.0 + (p[1] - cy) * scale)

    P = {k: tx(v) for k, v in verts.items()}

    def poly(keys: list[str]) -> str:
        return " ".join(f"{P[k][0]:.1f},{P[k][1]:.1f}" for k in keys)

    # Nhãn cạnh D (t3->t2 hoặc b3->b2), R (t1->t2 hoặc b1->b2), C (t2->b2)
    mid_d = ((P["b3"][0] + P["b2"][0]) / 2.0, (P["b3"][1] + P["b2"][1]) / 2.0 + 11.0)
    mid_r = ((P["b1"][0] + P["b2"][0]) / 2.0 + 8.0, (P["b1"][1] + P["b2"][1]) / 2.0 + 10.0)
    mid_h = (P["t1"][0] + 7.0, (P["t1"][1] + P["b1"][1]) / 2.0 + 2.0)

    h_label = f"C {h_val:.0f}" if has_h else "C ?"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_width}" height="{svg_height}" '
        f'viewBox="0 0 {svg_width} {svg_height}" role="img" aria-label="Hộp 3D đẳng giác">'
        # 3 mặt nhìn thấy: Trái-trước (cạnh D), Phải-trước (cạnh R), Nắp trên
        f'<polygon points="{poly(["t3", "t2", "b2", "b3"])}" fill="#ECE7DC" stroke="#1B1A17" stroke-width="1.2" stroke-linejoin="round"/>'
        f'<polygon points="{poly(["t1", "t2", "b2", "b1"])}" fill="#DFD8C8" stroke="#1B1A17" stroke-width="1.2" stroke-linejoin="round"/>'
        f'<polygon points="{poly(["t0", "t1", "t2", "t3"])}" fill="#FFFEFB" stroke="#1B1A17" stroke-width="1.2" stroke-linejoin="round"/>'
        # Đường băng keo trang trí tinh tế trên nắp hộp
        f'<line x1="{(P["t0"][0]+P["t3"][0])/2:.1f}" y1="{(P["t0"][1]+P["t3"][1])/2:.1f}" '
        f'x2="{(P["t1"][0]+P["t2"][0])/2:.1f}" y2="{(P["t1"][1]+P["t2"][1])/2:.1f}" '
        f'stroke="#C7BEAD" stroke-width="1.1" stroke-dasharray="3 2"/>'
        # Điểm nhấn góc
        f'<circle cx="{P["t2"][0]:.1f}" cy="{P["t2"][1]:.1f}" r="2.2" fill="#C2412D"/>'
        # Ký hiệu D, R, C
        f'<text x="{mid_d[0]:.1f}" y="{min(svg_height - 3, mid_d[1]):.1f}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#1B1A17">D {l_val:.1f}</text>'
        f'<text x="{min(svg_width - 14, mid_r[0]):.1f}" y="{min(svg_height - 3, mid_r[1]):.1f}" text-anchor="middle" '
        f'font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="600" fill="#285943">R {w_val:.1f}</text>'
        f'<text x="{min(svg_width - 10, mid_h[0]):.1f}" y="{mid_h[1]:.1f}" text-anchor="start" '
        f'font-family="JetBrains Mono, monospace" font-size="8" fill="#6B665D">{h_label}</text>'
        f"</svg>"
    )


def render_parcel_slip_html(
    *,
    name: str,
    length_cm: float,
    width_cm: float,
    height_cm: float | None,
    quality_grade: str | None,
    quality_score: int | None,
    quality_reasons: list[str] | None,
    carton: CartonRecommendation | None,
    meta_items: list[str],
    warnings: list[str] | None = None,
    is_manual_quad: bool = False,
) -> str:
    """Trả về mã HTML sạch của thẻ Phiếu Đo Bưu Kiện (Parcel Spec Slip)."""
    grade = quality_grade or "Khá"
    if grade == "Tốt":
        badge_cls, badge_icon = "sb-badge-good", "shield"
    elif grade == "Khá":
        badge_cls, badge_icon = "sb-badge-fair", "target"
    else:
        badge_cls, badge_icon = "sb-badge-poor", "alert"

    score_txt = f" · {quality_score}/100" if quality_score is not None else ""
    tooltip = html.escape(" · ".join(quality_reasons or []), quote=True)
    iso_svg = isometric_box_svg(length_cm, width_cm, height_cm)

    has_h = height_cm is not None and height_cm > 0
    dim_cls = "sb-dim-grid has-h" if has_h else "sb-dim-grid"
    h_block = (
        f'<div><div class="sb-dim-label">Chiều cao</div>'
        f'<div class="sb-dim-val">{height_cm:.1f}<span class="sb-dim-unit">cm</span></div></div>'
        if has_h
        else ""
    )

    carton_html = ""
    if carton is not None:
        tier_cls = "sb-carton-tier oversize" if carton.is_oversize else "sb-carton-tier"
        carton_html = (
            '<div class="sb-carton-box">'
            f'<div><span class="{tier_cls}">{html.escape(carton.tier)}</span>'
            f'<span style="font-size:0.82rem;font-weight:600;color:#1B1A17">{html.escape(carton.label)}</span></div>'
            f'<span style="font-size:0.74rem;color:#6B665D">{html.escape(carton.note)}</span>'
            "</div>"
        )

    manual_tag = (
        f'<span class="sb-badge sb-badge-fair" style="margin-left:6px">Đã chỉnh 4 góc</span>'
        if is_manual_quad
        else ""
    )

    meta_html = "".join(f"<span>{html.escape(item)}</span>" for item in meta_items if item)
    warn_html = ""
    if warnings:
        items = "<br>".join(html.escape(w) for w in warnings)
        warn_html = f'<div class="sb-warn-strip">{items}</div>'

    raw_html = f"""
    <div class="sb-slip">
      <div class="sb-slip-head">
        <div>
          <div class="sb-slip-kicker">Phiếu đo bưu kiện{manual_tag}</div>
          <div class="sb-slip-name">{html.escape(name)}</div>
        </div>
        <span class="sb-badge {badge_cls}" title="{tooltip}">
          {svg_icon(badge_icon, 13)} Góc chụp: {html.escape(grade)}{score_txt}
        </span>
      </div>
      <div class="sb-slip-body">
        <div class="{dim_cls}">
          <div>
            <div class="sb-dim-label">Chiều dài</div>
            <div class="sb-dim-val">{length_cm:.1f}<span class="sb-dim-unit">cm</span></div>
          </div>
          <div>
            <div class="sb-dim-label">Chiều rộng</div>
            <div class="sb-dim-val">{width_cm:.1f}<span class="sb-dim-unit">cm</span></div>
          </div>
          {h_block}
        </div>
        <div class="sb-slip-visual-row">
          <div class="sb-iso-frame">{iso_svg}</div>
          {carton_html}
        </div>
      </div>
      <div class="sb-slip-foot">{meta_html}</div>
      {warn_html}
    </div>
    """
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def format_copy_dimensions(length_cm: float, width_cm: float, height_cm: float | None = None) -> str:
    if height_cm is not None and height_cm > 0:
        return f"{length_cm:.1f} × {width_cm:.1f} × {height_cm:.1f} cm"
    return f"{length_cm:.1f} × {width_cm:.1f} cm"
