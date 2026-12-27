"""Hành động nhanh trên Phiếu Đo: Copy kích thước 1-click, In nhãn nhiệt A6, âm báo Web Audio API."""
from __future__ import annotations

import re

import streamlit as st


def _safe_key(key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", str(key)).strip("-")
    return cleaned or "sb-comp"

_ACTIONS_CSS = """
:host {
  display: block;
  font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.act-row {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
}
.act-btn {
  flex: 1;
  min-width: 140px;
  appearance: none;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 8px 12px;
  border-radius: 6px;
  border: 1px solid #C7BEAD;
  background: #FFFEFB;
  color: #1B1A17;
  font-family: inherit;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.14s, border-color 0.14s, color 0.14s;
}
.act-btn:hover {
  background: #F1ECE0;
  border-color: #1B1A17;
}
.act-btn.copied {
  background: #EAF2ED;
  border-color: #285943;
  color: #285943;
}
"""

_ACTIONS_HTML = """
<div class="act-row">
  <button type="button" class="act-btn" data-el="copyBtn">
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/></svg>
    <span data-el="copyLbl">Sao chép kích thước</span>
  </button>
  <button type="button" class="act-btn" data-el="printBtn">
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"/><path d="M6 9V3a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v6"/><rect width="12" height="8" x="6" y="14" rx="1"/></svg>
    <span data-el="printLbl">In nhãn A6</span>
  </button>
</div>
"""

_ACTIONS_JS = """
function openPrintHtml(htmlContent) {
  const blob = new Blob([htmlContent], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const win = window.open(url, '_blank', 'width=520,height=740');
  if (!win) {
    const iframe = document.createElement('iframe');
    iframe.style.cssText = 'position:fixed;right:0;bottom:0;width:0;height:0;border:0';
    document.body.appendChild(iframe);
    iframe.contentDocument.open();
    iframe.contentDocument.write(htmlContent);
    iframe.contentDocument.close();
    setTimeout(() => {
      try { iframe.contentWindow.focus(); iframe.contentWindow.print(); } catch {}
      setTimeout(() => iframe.remove(), 2000);
    }, 300);
  } else {
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }
}

export default function(component) {
  const { data, parentElement } = component;
  const copyBtn = parentElement.querySelector('[data-el="copyBtn"]');
  const copyLbl = parentElement.querySelector('[data-el="copyLbl"]');
  const printBtn = parentElement.querySelector('[data-el="printBtn"]');
  const printLbl = parentElement.querySelector('[data-el="printLbl"]');

  copyBtn.style.display = data.show_copy === false ? 'none' : 'inline-flex';
  printBtn.style.display = data.show_print === false ? 'none' : 'inline-flex';
  if (data.print_label) printLbl.textContent = data.print_label;
  if (data.copy_label) copyLbl.textContent = data.copy_label;

  copyBtn.onclick = async () => {
    const txt = String(data.copy_text || '');
    try {
      await navigator.clipboard.writeText(txt);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = txt;
      ta.style.cssText = 'position:fixed;opacity:0';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); } catch {}
      ta.remove();
    }
    copyBtn.classList.add('copied');
    copyLbl.textContent = 'Đã sao chép: ' + txt;
    setTimeout(() => {
      copyBtn.classList.remove('copied');
      copyLbl.textContent = data.copy_label || 'Sao chép kích thước';
    }, 1800);
  };

  printBtn.onclick = () => {
    if (data.label_html) openPrintHtml(data.label_html);
  };
}
"""

_slip_actions_component = st.components.v2.component(
    "scanbox_slip_actions",
    html=_ACTIONS_HTML,
    css=_ACTIONS_CSS,
    js=_ACTIONS_JS,
    isolate_styles=True,
)

_BEEP_JS = """
export default function(component) {
  const { data } = component;
  const nonce = data && data.nonce;
  if (!nonce || window.__sbLastBeep === nonce) return;
  window.__sbLastBeep = nonce;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    const playTone = (freq, start, dur) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, start);
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.exponentialRampToValueAtTime(0.075, start + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + dur + 0.01);
    };
    playTone(880, now, 0.08);
    playTone(1174.66, now + 0.085, 0.11);
    setTimeout(() => { try { ctx.close(); } catch {} }, 400);
  } catch {}
}
"""

_beep_component = st.components.v2.component(
    "scanbox_beep_trigger",
    js=_BEEP_JS,
    isolate_styles=True,
)


def render_slip_actions(copy_text: str, label_html: str, key: str) -> None:
    _slip_actions_component(
        data={
            "copy_text": copy_text,
            "copy_label": "Sao chép kích thước",
            "label_html": label_html,
            "print_label": "In nhãn A6",
            "show_copy": True,
            "show_print": True,
        },
        key=_safe_key(key),
    )


def render_batch_print_button(label_html: str, count: int, key: str) -> None:
    _slip_actions_component(
        data={
            "copy_text": "",
            "label_html": label_html,
            "print_label": f"In lô nhãn A6 ({count})",
            "show_copy": False,
            "show_print": True,
        },
        key=_safe_key(key),
    )


def render_beep_trigger(nonce: str | int, key: str = "sb-station-beep") -> None:
    if nonce:
        _beep_component(data={"nonce": str(nonce)}, key=_safe_key(key))
