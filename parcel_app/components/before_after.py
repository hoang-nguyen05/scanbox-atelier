"""Component kéo trượt so sánh Trước / Sau (Ảnh gốc vs Khung đo)."""
from __future__ import annotations

import base64
import re

import cv2
import numpy as np
import streamlit as st

_BA_CSS = """
:host {
  display: block;
  font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.ba-frame {
  position: relative;
  width: 100%;
  overflow: hidden;
  border-radius: 6px;
  border: 1px solid #DDD6C7;
  background: #23211E;
  user-select: none;
  touch-action: none;
  cursor: ew-resize;
}
.ba-frame img {
  display: block;
  width: 100%;
  height: auto;
  pointer-events: none;
}
.ba-after {
  position: absolute;
  inset: 0;
  overflow: hidden;
  clip-path: inset(0 0 0 50%);
}
.ba-divider {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 50%;
  width: 2px;
  background: #FFFEFB;
  transform: translateX(-1px);
  pointer-events: none;
}
.ba-handle {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: #FFFEFB;
  border: 1.5px solid #1B1A17;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #1B1A17;
  pointer-events: none;
}
.ba-tag {
  position: absolute;
  top: 10px;
  padding: 3px 8px;
  border-radius: 4px;
  font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace;
  font-size: 11px;
  font-weight: 600;
  background: rgba(27, 26, 23, 0.82);
  color: #FFFEFB;
  pointer-events: none;
}
.ba-tag.left { left: 10px; }
.ba-tag.right { right: 10px; }
"""

_BA_HTML = """
<div class="ba-frame" data-el="frame">
  <img data-el="before" alt="Ảnh gốc">
  <div class="ba-after" data-el="afterWrap">
    <img data-el="after" alt="Ảnh khung đo">
  </div>
  <div class="ba-divider" data-el="divider">
    <div class="ba-handle">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 3 12 9 6"/><polyline points="15 6 21 12 15 18"/></svg>
    </div>
  </div>
  <span class="ba-tag left">Ảnh gốc</span>
  <span class="ba-tag right">Khung đo</span>
</div>
"""

_BA_JS = """
export default function(component) {
  const { data, parentElement } = component;
  const frame = parentElement.querySelector('[data-el="frame"]');
  const imgBefore = parentElement.querySelector('[data-el="before"]');
  const imgAfter = parentElement.querySelector('[data-el="after"]');
  const afterWrap = parentElement.querySelector('[data-el="afterWrap"]');
  const divider = parentElement.querySelector('[data-el="divider"]');

  imgBefore.src = data.before_uri;
  imgAfter.src = data.after_uri;

  let pct = 50;
  let dragging = false;

  function apply(p) {
    pct = Math.max(0, Math.min(100, p));
    afterWrap.style.clipPath = `inset(0 0 0 ${pct}%)`;
    divider.style.left = `${pct}%`;
  }

  function updateFromEvent(e) {
    const rect = frame.getBoundingClientRect();
    apply(((e.clientX - rect.left) / Math.max(rect.width, 1)) * 100);
  }

  frame.onpointerdown = (e) => {
    dragging = true;
    frame.setPointerCapture(e.pointerId);
    updateFromEvent(e);
  };
  frame.onpointermove = (e) => { if (dragging) updateFromEvent(e); };
  frame.onpointerup = () => { dragging = false; };
  frame.onpointercancel = () => { dragging = false; };
  apply(50);
}
"""

_ba_component = st.components.v2.component(
    "scanbox_before_after",
    html=_BA_HTML,
    css=_BA_CSS,
    js=_BA_JS,
    isolate_styles=True,
)


def _to_jpg_uri(img_bgr: np.ndarray, max_side: int = 1200) -> str:
    h, w = img_bgr.shape[:2]
    sc = min(1.0, max_side / max(h, w, 1))
    vis = cv2.resize(img_bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1.0 else img_bgr
    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_before_after(before_bgr: np.ndarray, after_bgr: np.ndarray, key: str) -> None:
    safe_k = re.sub(r"[^a-zA-Z0-9]+", "-", str(key)).strip("-") or "sb-ba"
    _ba_component(
        data={
            "before_uri": _to_jpg_uri(before_bgr),
            "after_uri": _to_jpg_uri(after_bgr),
        },
        key=safe_k,
    )
