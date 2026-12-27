"""Xuất bảng thống kê ra Excel (.xlsx)."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from cartons import format_carton_short
from pricing import Tariff

COLUMNS = {
    "stt": "STT",
    "ma_van_don": "Mã vận đơn",
    "ten_anh": "Tên ảnh",
    "nguon": "Nguồn",
    "thoi_gian": "Thời gian",
    "vat_chuan": "Vật chuẩn",
    "phuong_phap": "Phương pháp tách",
    "nan_phoi_canh": "Nắn phối cảnh",
    "px_per_cm": "px/cm",
    "goc_nghieng": "Góc nghiêng (°)",
    "dai_cm": "Dài (cm)",
    "rong_cm": "Rộng (cm)",
    "cao_cm": "Cao (cm)",
    "carton_size": "Cỡ thùng gợi ý",
    "can_nang_kg": "Cân nặng thực (kg)",
    "kl_quy_doi": "KL quy đổi (kg)",
    "kl_tinh_cuoc": "KL tính cước (kg)",
    "cuoc_vnd": "Cước ước tính (VNĐ)",
    "ghi_chu": "Ghi chú",
}


def _style(ws, header_fill="285943"):
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor=header_fill)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, col in enumerate(ws.columns, 1):
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[get_column_letter(i)].width = min(45, max(10, width + 2))
    ws.freeze_panes = "A2"


def _apply_number_formats(ws):
    hdr = [c.value for c in ws[1]]
    for key, fmt in (("Cước ước tính (VNĐ)", "#,##0"), ("Dài (cm)", "0.0"), ("Rộng (cm)", "0.0"), ("Cao (cm)", "0.0")):
        if key in hdr:
            col = get_column_letter(hdr.index(key) + 1)
            for cell in ws[col][1:]:
                cell.number_format = fmt


def _ensure_carton_column(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "dai_cm" not in df.columns or "rong_cm" not in df.columns:
        return df
    out = df.copy()
    existing = out["carton_size"] if "carton_size" in out.columns else pd.Series([""] * len(out), index=out.index)
    heights = out["cao_cm"] if "cao_cm" in out.columns else pd.Series([None] * len(out), index=out.index)
    filled = []
    for cur, l_cm, w_cm, h_cm in zip(existing, out["dai_cm"], out["rong_cm"], heights):
        txt = "" if pd.isna(cur) else str(cur).strip()
        if not txt and not pd.isna(l_cm) and not pd.isna(w_cm):
            txt = format_carton_short(l_cm, w_cm, None if pd.isna(h_cm) else h_cm)
        filled.append(txt)
    out["carton_size"] = filled
    return out


def build_excel(df: pd.DataFrame, tariff: Tariff | None = None) -> bytes:
    """tariff=None: chỉ xuất số đo + cỡ thùng gợi ý, không có cột/sheet cước."""
    work = _ensure_carton_column(df)
    if tariff is None:
        work = work.drop(columns=[c for c in ("cao_cm", "can_nang_kg", "kl_quy_doi", "kl_tinh_cuoc", "cuoc_vnd")
                                  if c in work.columns])
    detail = work[[c for c in COLUMNS if c in work.columns]].rename(columns=COLUMNS)
    ok = work[work["dai_cm"].notna()] if "dai_cm" in work.columns else work.iloc[0:0]
    rows = [
        ["Số ảnh xử lý", len(work)],
        ["Số kiện đo thành công", len(ok)],
        ["Số ảnh lỗi", len(work) - len(ok)],
        ["Dài trung bình (cm)", round(ok["dai_cm"].mean(), 2) if len(ok) else None],
        ["Rộng trung bình (cm)", round(ok["rong_cm"].mean(), 2) if len(ok) and "rong_cm" in ok.columns else None],
        ["Dài lớn nhất (cm)", ok["dai_cm"].max() if len(ok) else None],
        ["Rộng lớn nhất (cm)", ok["rong_cm"].max() if len(ok) and "rong_cm" in ok.columns else None],
    ]
    if tariff is not None:
        total_wt = (
            round(float(pd.to_numeric(ok["kl_tinh_cuoc"], errors="coerce").fillna(0).sum()), 3)
            if "kl_tinh_cuoc" in ok.columns else 0.0
        )
        total_fee = (
            int(pd.to_numeric(ok["cuoc_vnd"], errors="coerce").fillna(0).sum())
            if "cuoc_vnd" in ok.columns else 0
        )
        rows += [
            ["Tổng KL tính cước (kg)", total_wt],
            ["Tổng cước ước tính (VNĐ, giả định)", total_fee],
        ]
    rows.append(["Thời điểm xuất", datetime.now().strftime("%d/%m/%Y %H:%M")])
    summary = pd.DataFrame(rows, columns=["Chỉ tiêu", "Giá trị"])

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        detail.to_excel(xw, sheet_name="Chi tiết", index=False)
        summary.to_excel(xw, sheet_name="Tổng hợp", index=False)
        sheet_names = ["Chi tiết", "Tổng hợp"]
        if tariff is not None:
            bands = pd.DataFrame(tariff.bands, columns=["KL tối đa (kg)", "Giá (VNĐ)"])
            assumptions = pd.DataFrame([
                ["Bảng giá", "GIẢ ĐỊNH để minh hoạ, không phải giá của hãng vận chuyển nào"],
                ["KL quy đổi", f"Dài x Rộng x Cao / {tariff.divisor:g}"],
                ["KL tính cước", "max(KL thực, KL quy đổi)"],
                ["Vượt bậc cuối", f"+{tariff.extra_per_kg:,.0f} VNĐ mỗi kg (làm tròn lên)"],
                ["Quá khổ", f"cạnh dài nhất > {tariff.oversize_cm:g} cm: +{tariff.oversize_pct:g}%"],
                ["Chiều cao mặc định", f"{tariff.default_height_cm:g} cm khi chưa nhập (ảnh 2D không đo được cao)"],
                ["Đo dài/rộng", "Mặt trên kiện hàng coi như cùng mặt phẳng với vật chuẩn; hộp cao sẽ bị đo lớn hơn thực tế"],
            ], columns=["Mục", "Giả định"])
            assumptions.to_excel(xw, sheet_name="Giả định", index=False)
            bands.to_excel(xw, sheet_name="Giả định", index=False, startrow=len(assumptions) + 2)
            sheet_names.append("Giả định")
        for name in sheet_names:
            _style(xw.sheets[name])
        _apply_number_formats(xw.sheets["Chi tiết"])
    return buf.getvalue()
