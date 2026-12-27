"""Gợi ý cỡ thùng carton chuẩn theo kích thước bưu kiện vừa đo."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CartonSpec:
    tier: str
    code: str
    length_cm: float
    width_cm: float
    height_cm: float
    note: str = ""


@dataclass(frozen=True)
class CartonRecommendation:
    tier: str
    code: str
    dims_cm: tuple[float, float, float] | None
    label: str
    short_label: str
    is_oversize: bool = False
    note: str = ""


# Danh mục thùng carton phổ biến tại Việt Nam (sắp xếp theo thể tích tăng dần)
STANDARD_CARTONS: tuple[CartonSpec, ...] = (
    CartonSpec("XS", "XS-1", 15.0, 10.0, 10.0, "Phụ kiện nhỏ, mỹ phẩm"),
    CartonSpec("S", "S-1", 20.0, 15.0, 10.0, "Hộp nhỏ tiêu chuẩn"),
    CartonSpec("S", "S-2", 25.0, 15.0, 12.0, "Hộp chữ nhật gọn"),
    CartonSpec("M", "M-1", 25.0, 20.0, 15.0, "Hộp trung vuông"),
    CartonSpec("M", "M-2", 30.0, 20.0, 15.0, "Hộp trung phổ thông"),
    CartonSpec("M", "M-3", 30.0, 25.0, 20.0, "Hộp trung rộng"),
    CartonSpec("L", "L-1", 35.0, 25.0, 20.0, "Hộp lớn tiêu chuẩn"),
    CartonSpec("L", "L-2", 40.0, 30.0, 20.0, "Hộp lớn thương mại điện tử"),
    CartonSpec("L", "L-3", 45.0, 35.0, 25.0, "Hộp lớn cao"),
    CartonSpec("XL", "XL-1", 50.0, 40.0, 30.0, "Thùng đại"),
    CartonSpec("XL", "XL-2", 60.0, 40.0, 40.0, "Thùng đại hàng cồng kềnh"),
    CartonSpec("XL", "XL-3", 70.0, 50.0, 50.0, "Thùng đại cỡ tối đa"),
)


def _fmt_num(x: float) -> str:
    return f"{int(x)}" if float(x).is_integer() else f"{x:.1f}"


def suggest_carton(
    length_cm: float | None,
    width_cm: float | None,
    height_cm: float | None = None,
    margin_cm: float = 1.0,
    catalog: tuple[CartonSpec, ...] = STANDARD_CARTONS,
) -> CartonRecommendation | None:
    """Tìm cỡ thùng carton nhỏ nhất vừa vặn cho kiện hàng (cộng thêm khoảng hở đóng gói)."""
    if length_cm is None or width_cm is None:
        return None
    try:
        l_val = float(length_cm)
        w_val = float(width_cm)
        h_val = float(height_cm) if (height_cm is not None and float(height_cm) > 0) else None
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(l_val) and math.isfinite(w_val)) or l_val <= 0 or w_val <= 0:
        return None
    if h_val is not None and not math.isfinite(h_val):
        h_val = None

    margin = max(0.0, float(margin_cm))
    req_l = max(l_val, w_val) + margin
    req_w = min(l_val, w_val) + margin
    req_h = (h_val + margin) if h_val is not None else None

    candidates: list[tuple[float, CartonSpec]] = []
    for spec in catalog:
        c_l = max(spec.length_cm, spec.width_cm)
        c_w = min(spec.length_cm, spec.width_cm)
        if c_l + 1e-6 >= req_l and c_w + 1e-6 >= req_w:
            if req_h is None or spec.height_cm + 1e-6 >= req_h:
                vol = spec.length_cm * spec.width_cm * spec.height_cm
                candidates.append((vol, spec))

    if candidates:
        _, best = min(candidates, key=lambda item: (item[0], item[1].length_cm, item[1].width_cm))
        dims = (best.length_cm, best.width_cm, best.height_cm)
        dim_str = f"{_fmt_num(best.length_cm)}×{_fmt_num(best.width_cm)}×{_fmt_num(best.height_cm)} cm"
        return CartonRecommendation(
            tier=best.tier,
            code=best.code,
            dims_cm=dims,
            label=f"Cỡ {best.tier} · {dim_str}",
            short_label=f"{best.tier} ({_fmt_num(best.length_cm)}×{_fmt_num(best.width_cm)}×{_fmt_num(best.height_cm)})",
            is_oversize=False,
            note=best.note,
        )

    return CartonRecommendation(
        tier="Quá khổ",
        code="CUSTOM",
        dims_cm=None,
        label="Quá khổ · Đóng thùng đặt riêng",
        short_label="Quá khổ",
        is_oversize=True,
        note="Vượt kích thước thùng carton tiêu chuẩn",
    )


def format_carton_short(
    length_cm: float | None,
    width_cm: float | None,
    height_cm: float | None = None,
) -> str:
    rec = suggest_carton(length_cm, width_cm, height_cm)
    return rec.short_label if rec is not None else ""
