"""Sinh trang HTML in nhãn dán nhiệt khổ A6 (100x150 mm) dùng chung cho PC và Mobile."""
from __future__ import annotations

import base64
import html
from datetime import datetime
from typing import Any

import cv2

from cartons import format_carton_short


def _make_qr_data_uri(payload: str) -> str:
    text = (payload or "SCANBOX").strip()[:200]
    try:
        qr = cv2.QRCodeEncoder.create().encode(text)
        qr = cv2.copyMakeBorder(qr, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=255)
        qr = cv2.resize(qr, (180, 180), interpolation=cv2.INTER_NEAREST)
        ok, buf = cv2.imencode(".png", qr)
        if ok:
            return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        pass
    return ""


def _fmt_dim(val: Any) -> str:
    if val is None or val == "":
        return "—"
    try:
        return f"{float(val):.1f}"
    except (TypeError, ValueError):
        return "—"


def _render_single_card(rec: dict[str, Any]) -> str:
    waybill = str(rec.get("ma_van_don") or "").strip()
    name = str(rec.get("ten_anh") or "Kiện hàng").strip()
    when = str(rec.get("thoi_gian") or datetime.now().strftime("%d/%m/%Y %H:%M")).strip()
    ref = str(rec.get("vat_chuan") or "—").strip()
    method = str(rec.get("phuong_phap") or "—").strip()
    source = str(rec.get("nguon") or "ScanBox").strip()

    l_cm = rec.get("dai_cm")
    w_cm = rec.get("rong_cm")
    h_cm = rec.get("cao_cm")
    carton = str(rec.get("carton_size") or "").strip()
    if not carton and l_cm and w_cm:
        carton = format_carton_short(l_cm, w_cm, h_cm)

    dim_line = f"{_fmt_dim(l_cm)} × {_fmt_dim(w_cm)}"
    if h_cm:
        dim_line += f" × {_fmt_dim(h_cm)}"
    dim_line += " cm"

    qr_payload = waybill if waybill else f"SCANBOX|{name}|{dim_line}"
    qr_uri = _make_qr_data_uri(qr_payload)
    qr_img = (
        f'<img class="qr" src="{qr_uri}" alt="QR mã kiện">'
        if qr_uri
        else '<div class="qr-fallback">QR</div>'
    )

    wb_display = html.escape(waybill if waybill else "CHƯA CÓ MÃ VẬN ĐƠN")
    carton_display = html.escape(carton if carton else "Tự chọn thùng")

    # Vạch mô phỏng mã vạch chỉ mang tính thẩm mỹ tem phiếu
    bars = "".join(
        f'<span style="width:{2 + (ord(c) % 3)}px;margin-right:{1 + (ord(c) % 2)}px"></span>'
        for c in (waybill or name or "SCANBOX001")[:26]
    )

    return f"""
    <article class="label-a6">
      <header class="lbl-head">
        <div>
          <div class="brand">SCANBOX ATELIER</div>
          <div class="sub">PHIẾU ĐO KÍCH THƯỚC · A6 100×150MM</div>
        </div>
        <div class="stamp">{html.escape(source.upper())}</div>
      </header>

      <section class="waybill-box">
        <div class="kicker">MÃ VẬN ĐƠN</div>
        <div class="wb-code">{wb_display}</div>
        <div class="wb-file">Tệp: {html.escape(name)}</div>
      </section>

      <section class="spec-grid">
        <div class="spec-cell">
          <div class="kicker">DÀI</div>
          <div class="val">{_fmt_dim(l_cm)}<span>cm</span></div>
        </div>
        <div class="spec-cell">
          <div class="kicker">RỘNG</div>
          <div class="val">{_fmt_dim(w_cm)}<span>cm</span></div>
        </div>
        <div class="spec-cell">
          <div class="kicker">CAO</div>
          <div class="val">{_fmt_dim(h_cm)}<span>cm</span></div>
        </div>
      </section>

      <section class="mid-row">
        <div class="mid-info">
          <div class="kicker">CỠ THÙNG CARTON GỢI Ý</div>
          <div class="carton-val">{carton_display}</div>
          <div class="meta-list">
            <div><strong>Vật chuẩn:</strong> {html.escape(ref)}</div>
            <div><strong>Phương pháp:</strong> {html.escape(method)}</div>
            <div><strong>Thời gian:</strong> {html.escape(when)}</div>
          </div>
        </div>
        <div class="qr-wrap">
          {qr_img}
          <div class="qr-cap">QUÉT MÃ KIỆN</div>
        </div>
      </section>

      <footer class="lbl-foot">
        <div class="bars" aria-hidden="true">{bars}</div>
        <div class="foot-text">{html.escape(dim_line)} · {html.escape(when)}</div>
      </footer>
    </article>
    """


def render_a6_batch_html(records: list[dict[str, Any]], auto_print: bool = False) -> str:
    """Tạo tài liệu HTML độc lập chứa 1 hoặc nhiều nhãn nhiệt A6 (mỗi nhãn 1 trang in 100×150mm)."""
    cards = "\n".join(_render_single_card(r) for r in records) if records else (
        '<div style="padding:24px;text-align:center;font-family:sans-serif">Chưa có kiện hàng hợp lệ để in nhãn.</div>'
    )
    count = len(records)
    title = f"In {count} nhãn A6 — ScanBox Atelier" if count != 1 else "Nhãn nhiệt A6 — ScanBox Atelier"
    auto_js = "<script>window.addEventListener('load', () => setTimeout(() => window.print(), 250));</script>" if auto_print else ""

    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  @page {{ size: 100mm 150mm; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #F6F3EC;
    color: #1B1A17;
    font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    padding: 18px;
  }}
  .toolbar {{
    max-width: 100mm;
    margin: 0 auto 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 10px 12px;
    background: #FFFEFB;
    border: 1px solid #DDD6C7;
    border-radius: 6px;
  }}
  .toolbar span {{ font-size: 13px; color: #6B665D; }}
  .btn-print {{
    appearance: none;
    border: 1px solid #C2412D;
    background: #C2412D;
    color: #FFFEFB;
    border-radius: 5px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }}
  .btn-print:hover {{ background: #A53523; }}
  .label-a6 {{
    width: 100mm;
    min-height: 148mm;
    margin: 0 auto 16px;
    background: #FFFFFF;
    border: 1.5px solid #1B1A17;
    padding: 6mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
    break-after: page;
  }}
  .label-a6:last-child {{ page-break-after: auto; break-after: auto; }}
  .lbl-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    border-bottom: 1.5px solid #1B1A17;
    padding-bottom: 3.5mm;
  }}
  .brand {{
    font-family: Georgia, serif;
    font-size: 15pt;
    font-weight: 700;
    letter-spacing: 0.02em;
  }}
  .sub {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 7pt;
    color: #555;
    letter-spacing: 0.08em;
    margin-top: 1mm;
  }}
  .stamp {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 7.5pt;
    font-weight: 700;
    border: 1.2px solid #1B1A17;
    padding: 1.5mm 2.5mm;
    letter-spacing: 0.08em;
  }}
  .waybill-box {{
    padding: 4mm 0;
    border-bottom: 1px dashed #1B1A17;
  }}
  .kicker {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 7pt;
    letter-spacing: 0.1em;
    color: #6B665D;
    margin-bottom: 1.2mm;
  }}
  .wb-code {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 15pt;
    font-weight: 700;
    letter-spacing: 0.04em;
    word-break: break-all;
  }}
  .wb-file {{
    font-size: 8.5pt;
    color: #6B665D;
    margin-top: 1.5mm;
  }}
  .spec-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    border-bottom: 1px dashed #1B1A17;
  }}
  .spec-cell {{
    padding: 4mm 2mm;
    border-right: 1px solid #DDD6C7;
    text-align: center;
  }}
  .spec-cell:last-child {{ border-right: none; }}
  .val {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 18pt;
    font-weight: 700;
    line-height: 1.1;
  }}
  .val span {{
    font-size: 8.5pt;
    font-weight: 500;
    margin-left: 1mm;
    color: #6B665D;
  }}
  .mid-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 4mm;
    padding: 4mm 0;
    flex: 1;
  }}
  .mid-info {{ flex: 1; }}
  .carton-val {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 11.5pt;
    font-weight: 700;
    padding: 1.8mm 2.5mm;
    border: 1.2px solid #1B1A17;
    display: inline-block;
    margin-bottom: 3mm;
  }}
  .meta-list {{
    font-size: 8pt;
    line-height: 1.55;
    color: #333;
  }}
  .qr-wrap {{
    width: 30mm;
    text-align: center;
    flex-shrink: 0;
  }}
  .qr {{
    width: 28mm;
    height: 28mm;
    border: 1px solid #DDD6C7;
    display: block;
    margin: 0 auto;
  }}
  .qr-cap {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 6.5pt;
    letter-spacing: 0.08em;
    color: #6B665D;
    margin-top: 1mm;
  }}
  .lbl-foot {{
    border-top: 1.5px solid #1B1A17;
    padding-top: 3mm;
    text-align: center;
  }}
  .bars {{
    height: 10mm;
    display: flex;
    justify-content: center;
    align-items: stretch;
    margin-bottom: 1.5mm;
  }}
  .bars span {{
    display: inline-block;
    background: #1B1A17;
  }}
  .foot-text {{
    font-family: ui-monospace, Consolas, monospace;
    font-size: 7.5pt;
    color: #555;
  }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .toolbar {{ display: none !important; }}
    .label-a6 {{ border: none; margin: 0; width: 100mm; height: 150mm; }}
  }}
</style>
</head>
<body>
  <div class="toolbar">
    <span>Nhãn nhiệt A6 (100×150 mm) · {count} phiếu</span>
    <button class="btn-print" onclick="window.print()">In nhãn A6</button>
  </div>
  {cards}
  {auto_js}
</body>
</html>"""


def render_a6_label_html(record: dict[str, Any], auto_print: bool = False) -> str:
    return render_a6_batch_html([record], auto_print=auto_print)
