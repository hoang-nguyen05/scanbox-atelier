"""HTML5 Canvas tương tác: kéo vẽ ROI và kéo tinh chỉnh 4 đỉnh góc hộp theo thời gian thực."""
from __future__ import annotations

import base64
import re
from typing import Any

import cv2
import numpy as np
import streamlit as st

_CANVAS_CSS = """
:host {
  display: block;
  font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: #1B1A17;
}
.sb-canvas-wrap {
  background: #FFFEFB;
  border: 1px solid #DDD6C7;
  border-radius: 6px;
  overflow: hidden;
}
.sb-toolbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 8px 10px;
  background: #ECE7DC;
  border-bottom: 1px solid #DDD6C7;
  flex-wrap: wrap;
}
.sb-tool-group {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.sb-tbtn {
  appearance: none;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 5px 10px;
  border-radius: 4px;
  border: 1px solid #C7BEAD;
  background: #FFFEFB;
  color: #1B1A17;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  font-family: inherit;
  transition: background 0.12s, border-color 0.12s;
}
.sb-tbtn:hover { background: #F6F3EC; border-color: #1B1A17; }
.sb-tbtn.active {
  background: #1B1A17;
  color: #FFFEFB;
  border-color: #1B1A17;
}
.sb-tbtn.reset-hi {
  border-color: #C2412D;
  color: #C2412D;
}
.sb-tbtn.reset-hi:hover {
  background: #FCEEEB;
}
.sb-live-readout {
  font-family: 'JetBrains Mono', ui-monospace, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-size: 12px;
  font-weight: 600;
  color: #285943;
  background: #EAF2ED;
  border: 1px solid #BDD5C8;
  padding: 4px 9px;
  border-radius: 4px;
  white-space: nowrap;
}
.sb-stage {
  position: relative;
  width: 100%;
  background: #23211E;
  display: flex;
  align-items: center;
  justify-content: center;
  user-select: none;
  touch-action: none;
}
canvas {
  display: block;
  width: 100%;
  height: auto;
  cursor: crosshair;
}
.sb-hint {
  padding: 7px 11px;
  font-size: 11.5px;
  color: #6B665D;
  background: #FAF8F3;
  border-top: 1px solid #DDD6C7;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
"""

_CANVAS_HTML = """
<div class="sb-canvas-wrap">
  <div class="sb-toolbar">
    <div class="sb-tool-group">
      <button type="button" class="sb-tbtn" data-mode="quad" title="Kéo 4 chấm tròn ở góc hộp để tính lại kích thước tức thì">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="3"/><line x1="12" y1="2" x2="12" y2="5"/><line x1="12" y1="19" x2="12" y2="22"/><line x1="2" y1="12" x2="5" y2="12"/><line x1="19" y1="12" x2="22" y2="12"/></svg>
        Tinh chỉnh 4 góc
      </button>
      <button type="button" class="sb-tbtn" data-mode="roi" title="Kéo vẽ hình chữ nhật quanh kiện hàng khi nền rối">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M18 22V8a2 2 0 0 0-2-2H2"/></svg>
        Khoanh vùng ROI
      </button>
      <button type="button" class="sb-tbtn" data-action="reset" title="Khôi phục kết quả tự động ban đầu">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/></svg>
        Đặt lại
      </button>
    </div>
    <div class="sb-live-readout" data-el="readout">—</div>
  </div>
  <div class="sb-stage">
    <canvas data-el="canvas"></canvas>
  </div>
  <div class="sb-hint">
    <span data-el="hint">Kéo 4 nút góc để tinh chỉnh khung hộp, hoặc chuyển sang Khoanh vùng ROI để vẽ vùng chọn trực tiếp.</span>
    <span data-el="legend">Xanh thông: khung hộp · Hổ phách: vật chuẩn</span>
  </div>
</div>
"""

_CANVAS_JS = """
export default function(component) {
  const { data, setTriggerValue, parentElement } = component;
  const root = parentElement;
  const canvas = root.querySelector('[data-el="canvas"]');
  const ctx = canvas.getContext('2d');
  const readoutEl = root.querySelector('[data-el="readout"]');
  const hintEl = root.querySelector('[data-el="hint"]');
  const btnQuad = root.querySelector('[data-mode="quad"]');
  const btnRoi = root.querySelector('[data-mode="roi"]');
  const btnReset = root.querySelector('[data-action="reset"]');

  if (!root._sbState) {
    root._sbState = {
      mode: null,
      imgKey: null,
      img: null,
      quad: null,
      roi: null,
      dragCorner: -1,
      hoverCorner: -1,
      drawingRoi: false,
      roiStart: null,
      roiCurrent: null,
    };
  }
  const st = root._sbState;
  const origW = Number(data.orig_w || 1);
  const origH = Number(data.orig_h || 1);
  const hasQuad = Array.isArray(data.box_points) && data.box_points.length === 4;

  // Đồng bộ chế độ mặc định nếu chưa chọn hoặc đổi ảnh
  const incomingKey = `${data.img_sig || ''}|${data.state_sig || ''}`;
  if (st.imgKey !== incomingKey) {
    st.imgKey = incomingKey;
    st.quad = hasQuad ? data.box_points.map(p => [Number(p[0]), Number(p[1])]) : null;
    st.roi = Array.isArray(data.roi) && data.roi.length === 4 ? [...data.roi] : null;
    if (!st.mode || (!hasQuad && st.mode === 'quad')) {
      st.mode = hasQuad ? 'quad' : 'roi';
    }
  }
  btnQuad.disabled = !hasQuad;
  btnQuad.style.opacity = hasQuad ? '1' : '0.45';
  btnReset.classList.toggle('reset-hi', Boolean(data.has_override));

  function updateModeUI() {
    btnQuad.classList.toggle('active', st.mode === 'quad');
    btnRoi.classList.toggle('active', st.mode === 'roi');
    canvas.style.cursor = st.mode === 'roi' ? 'crosshair' : (st.hoverCorner >= 0 ? 'grab' : 'default');
    hintEl.textContent = st.mode === 'quad'
      ? 'Kéo bất kỳ nút 1–4 nào để tinh chỉnh góc hộp; kích thước tự chiếu lại tức thì.'
      : 'Giữ chuột và kéo vẽ khung chữ nhật quanh kiện hàng, thả chuột để đo lại vùng chọn.';
  }

  function orderCyclic(pts) {
    let cx = 0, cy = 0;
    for (const p of pts) { cx += p[0]; cy += p[1]; }
    cx /= 4; cy /= 4;
    return [...pts].sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
  }

  function computeLiveDims(quadPts) {
    if (!quadPts || quadPts.length !== 4) return null;
    const ordered = orderCyclic(quadPts);
    const H = data.homography;
    let proj = ordered;
    let denom = Number(data.px_per_cm || 0);
    if (Array.isArray(H) && H.length === 3) {
      proj = ordered.map(([x, y]) => {
        const w = H[2][0] * x + H[2][1] * y + H[2][2];
        const inv = Math.abs(w) > 1e-9 ? 1 / w : 1;
        return [
          (H[0][0] * x + H[0][1] * y + H[0][2]) * inv,
          (H[1][0] * x + H[1][1] * y + H[1][2]) * inv,
        ];
      });
      denom = Number(data.work_px_per_cm || 0) || (Number(data.px_per_cm || 0) * Number(data.scale_factor || 1));
    }
    if (!denom || !isFinite(denom) || denom <= 0) return null;
    const edges = [];
    for (let k = 0; k < 4; k++) {
      const a = proj[k], b = proj[(k + 1) % 4];
      edges.push(Math.hypot(b[0] - a[0], b[1] - a[1]));
    }
    const a = (edges[0] + edges[2]) / 2;
    const b = (edges[1] + edges[3]) / 2;
    return {
      L: Math.max(a, b) / denom,
      W: Math.min(a, b) / denom,
      longIs01: a >= b,
      ordered,
    };
  }

  function toCanvas(pt) {
    return [pt[0] * (canvas.width / origW), pt[1] * (canvas.height / origH)];
  }

  function toOrig(cx, cy) {
    const rect = canvas.getBoundingClientRect();
    const rx = (cx - rect.left) / Math.max(rect.width, 1);
    const ry = (cy - rect.top) / Math.max(rect.height, 1);
    return [
      Math.max(0, Math.min(origW, rx * origW)),
      Math.max(0, Math.min(origH, ry * origH)),
    ];
  }

  function draw() {
    if (!st.img || !st.img.complete) return;
    const cw = canvas.width, ch = canvas.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.drawImage(st.img, 0, 0, cw, ch);

    // 1) Vẽ vật chuẩn (nét đứt hổ phách)
    if (Array.isArray(data.ref_points) && data.ref_points.length === 4) {
      ctx.save();
      ctx.beginPath();
      data.ref_points.forEach((p, idx) => {
        const [x, y] = toCanvas(p);
        if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.strokeStyle = '#B4691E';
      ctx.lineWidth = Math.max(2, cw / 380);
      ctx.setLineDash([6, 4]);
      ctx.stroke();
      ctx.restore();
    }

    // 2) Vẽ vùng ROI nếu có hoặc đang kéo
    const activeRoi = st.drawingRoi && st.roiStart && st.roiCurrent
      ? [
          Math.min(st.roiStart[0], st.roiCurrent[0]) / origW,
          Math.min(st.roiStart[1], st.roiCurrent[1]) / origH,
          Math.max(st.roiStart[0], st.roiCurrent[0]) / origW,
          Math.max(st.roiStart[1], st.roiCurrent[1]) / origH,
        ]
      : st.roi;
    if (activeRoi) {
      const rx = activeRoi[0] * cw, ry = activeRoi[1] * ch;
      const rw = (activeRoi[2] - activeRoi[0]) * cw, rh = (activeRoi[3] - activeRoi[1]) * ch;
      ctx.save();
      ctx.fillStyle = 'rgba(194, 65, 45, 0.08)';
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeStyle = '#C2412D';
      ctx.lineWidth = Math.max(2, cw / 360);
      ctx.setLineDash([8, 5]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.restore();
    }

    // 3) Vẽ khung 4 đỉnh hộp + nhãn kích thước live
    if (st.quad && st.quad.length === 4) {
      const dims = computeLiveDims(st.quad);
      const polyPts = st.quad.map(toCanvas);
      ctx.save();
      ctx.beginPath();
      polyPts.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = 'rgba(40, 89, 67, 0.14)';
      ctx.fill();
      ctx.strokeStyle = '#285943';
      ctx.lineWidth = Math.max(2.5, cw / 300);
      ctx.stroke();

      // Nhãn cạnh trên canvas
      if (dims) {
        readoutEl.textContent = `D ${dims.L.toFixed(1)} × R ${dims.W.toFixed(1)} cm`;
        const ordC = dims.ordered.map(toCanvas);
        const longEdge = dims.longIs01 ? [ordC[0], ordC[1]] : [ordC[1], ordC[2]];
        const shortEdge = dims.longIs01 ? [ordC[1], ordC[2]] : [ordC[0], ordC[1]];
        const labels = [
          { edge: longEdge, txt: `D ${dims.L.toFixed(1)} cm` },
          { edge: shortEdge, txt: `R ${dims.W.toFixed(1)} cm` },
        ];
        const fontPx = Math.max(12, Math.round(cw / 42));
        ctx.font = `600 ${fontPx}px "JetBrains Mono", monospace`;
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'center';
        for (const item of labels) {
          let mx = (item.edge[0][0] + item.edge[1][0]) / 2;
          let my = (item.edge[0][1] + item.edge[1][1]) / 2;
          const tw = ctx.measureText(item.txt).width + 14;
          const th = fontPx + 10;
          mx = Math.max(tw / 2 + 6, Math.min(cw - tw / 2 - 6, mx));
          my = Math.max(th / 2 + 6, Math.min(ch - th / 2 - 6, my));
          ctx.fillStyle = 'rgba(27, 26, 23, 0.86)';
          ctx.fillRect(mx - tw / 2, my - th / 2, tw, th);
          ctx.fillStyle = '#FFFEFB';
          ctx.fillText(item.txt, mx, my + 0.5);
        }
      } else if (data.length_cm && data.width_cm) {
        readoutEl.textContent = `D ${Number(data.length_cm).toFixed(1)} × R ${Number(data.width_cm).toFixed(1)} cm`;
      }

      // 4 nút neo góc kéo được
      const rBase = Math.max(8, cw / 72);
      polyPts.forEach(([x, y], idx) => {
        const active = st.dragCorner === idx || st.hoverCorner === idx;
        const r = active ? rBase * 1.25 : rBase;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = active ? '#C2412D' : '#FFFEFB';
        ctx.fill();
        ctx.lineWidth = 2.4;
        ctx.strokeStyle = active ? '#FFFEFB' : '#C2412D';
        ctx.stroke();

        ctx.fillStyle = active ? '#FFFEFB' : '#1B1A17';
        ctx.font = `700 ${Math.max(9, Math.round(rBase * 0.95))}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(String(idx + 1), x, y + 0.5);
      });
      ctx.restore();
    } else {
      readoutEl.textContent = 'Chế độ khoanh vùng ROI';
    }
  }

  function findHitCorner(clientX, clientY) {
    if (!st.quad || st.mode !== 'quad') return -1;
    const rect = canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    let best = -1, bestDist = 26;
    st.quad.forEach((p, idx) => {
      const sx = (p[0] / origW) * rect.width;
      const sy = (p[1] / origH) * rect.height;
      const d = Math.hypot(px - sx, py - sy);
      if (d < bestDist) { bestDist = d; best = idx; }
    });
    return best;
  }

  btnQuad.onclick = () => { if (hasQuad) { st.mode = 'quad'; updateModeUI(); draw(); } };
  btnRoi.onclick = () => { st.mode = 'roi'; updateModeUI(); draw(); };
  btnReset.onclick = () => {
    st.roi = null;
    setTriggerValue('action', { type: 'reset', nonce: Date.now() });
  };

  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    if (st.mode === 'quad') {
      const hit = findHitCorner(e.clientX, e.clientY);
      if (hit >= 0) {
        st.dragCorner = hit;
        canvas.style.cursor = 'grabbing';
        draw();
      }
    } else {
      st.drawingRoi = true;
      st.roiStart = toOrig(e.clientX, e.clientY);
      st.roiCurrent = [...st.roiStart];
      draw();
    }
  };

  canvas.onpointermove = (e) => {
    if (st.dragCorner >= 0 && st.quad) {
      st.quad[st.dragCorner] = toOrig(e.clientX, e.clientY);
      draw();
      return;
    }
    if (st.drawingRoi) {
      st.roiCurrent = toOrig(e.clientX, e.clientY);
      draw();
      return;
    }
    if (st.mode === 'quad') {
      const hit = findHitCorner(e.clientX, e.clientY);
      if (hit !== st.hoverCorner) {
        st.hoverCorner = hit;
        updateModeUI();
        draw();
      }
    }
  };

  function finishDrag(e) {
    if (st.dragCorner >= 0 && st.quad) {
      st.dragCorner = -1;
      canvas.style.cursor = 'grab';
      draw();
      setTriggerValue('action', {
        type: 'quad',
        points: st.quad.map(p => [Math.round(p[0] * 10) / 10, Math.round(p[1] * 10) / 10]),
        nonce: Date.now(),
      });
    } else if (st.drawingRoi && st.roiStart && st.roiCurrent) {
      st.drawingRoi = false;
      const x0 = Math.min(st.roiStart[0], st.roiCurrent[0]) / origW;
      const y0 = Math.min(st.roiStart[1], st.roiCurrent[1]) / origH;
      const x1 = Math.max(st.roiStart[0], st.roiCurrent[0]) / origW;
      const y1 = Math.max(st.roiStart[1], st.roiCurrent[1]) / origH;
      if (x1 - x0 >= 0.03 && y1 - y0 >= 0.03) {
        st.roi = [x0, y0, x1, y1];
        draw();
        setTriggerValue('action', {
          type: 'roi',
          roi: [
            Math.round(x0 * 1000) / 1000,
            Math.round(y0 * 1000) / 1000,
            Math.round(x1 * 1000) / 1000,
            Math.round(y1 * 1000) / 1000,
          ],
          nonce: Date.now(),
        });
      } else {
        draw();
      }
    }
  }
  canvas.onpointerup = finishDrag;
  canvas.onpointercancel = finishDrag;

  updateModeUI();
  const img = new Image();
  img.onload = () => {
    st.img = img;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    draw();
  };
  img.src = data.image_uri;
}
"""

_parcel_canvas_component = st.components.v2.component(
    "scanbox_parcel_canvas",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
    isolate_styles=True,
)


def _encode_preview_jpg(img_bgr: np.ndarray, max_side: int = 1200) -> str:
    h, w = img_bgr.shape[:2]
    sc = min(1.0, max_side / max(h, w, 1))
    vis = cv2.resize(img_bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1.0 else img_bgr
    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def render_parcel_canvas(
    *,
    img_bgr: np.ndarray,
    box_points: np.ndarray | None,
    ref_points: np.ndarray | None,
    homography_matrix: np.ndarray | None,
    px_per_cm: float | None,
    work_px_per_cm: float | None,
    scale_factor: float,
    length_cm: float | None,
    width_cm: float | None,
    roi: tuple[float, float, float, float] | None,
    has_override: bool,
    img_sig: str,
    state_sig: str,
    key: str,
) -> dict[str, Any] | None:
    """Hiển thị HTML5 Canvas cho phép kéo 4 đỉnh góc hoặc kéo vẽ ROI; trả về action dict nếu vừa tương tác."""
    h0, w0 = img_bgr.shape[:2]
    payload = {
        "image_uri": _encode_preview_jpg(img_bgr),
        "orig_w": int(w0),
        "orig_h": int(h0),
        "box_points": np.asarray(box_points, dtype=float).tolist() if box_points is not None else None,
        "ref_points": np.asarray(ref_points, dtype=float).tolist() if ref_points is not None else None,
        "homography": np.asarray(homography_matrix, dtype=float).tolist() if homography_matrix is not None else None,
        "px_per_cm": float(px_per_cm) if px_per_cm is not None else None,
        "work_px_per_cm": float(work_px_per_cm) if work_px_per_cm is not None else None,
        "scale_factor": float(scale_factor or 1.0),
        "length_cm": float(length_cm) if length_cm is not None else None,
        "width_cm": float(width_cm) if width_cm is not None else None,
        "roi": list(roi) if roi is not None else None,
        "has_override": bool(has_override),
        "img_sig": img_sig,
        "state_sig": state_sig,
    }
    safe_k = re.sub(r"[^a-zA-Z0-9]+", "-", str(key)).strip("-") or "sb-canvas"
    res = _parcel_canvas_component(
        data=payload,
        key=safe_k,
        on_action_change=lambda: None,
    )
    action = getattr(res, "action", None) if res is not None else None
    return action if isinstance(action, dict) else None
