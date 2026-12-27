"""Ước lượng cước vận chuyển.

!!! BẢNG GIÁ GIẢ ĐỊNH, chỉ để minh hoạ đồ án, KHÔNG phải giá của hãng nào. !!!
Sửa trực tiếp trong tariff.json (cùng thư mục) hoặc ở thanh bên của app.

Cách tính:
  KL quy đổi (kg) = Dài x Rộng x Cao (cm) / hệ_số_chia     (mặc định 6000)
  KL tính cước    = max(KL thực, KL quy đổi)   (thiếu cái nào thì dùng cái còn lại)
  Cước            = giá theo bậc khối lượng + phụ phí quá khổ (nếu cạnh dài nhất > ngưỡng)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

TARIFF_FILE = Path(__file__).with_name("tariff.json")


@dataclass
class Tariff:
    name: str = "Bảng giá GIẢ ĐỊNH (minh hoạ)"
    divisor: float = 6000.0
    # (khối lượng tối đa kg, giá VNĐ) theo thứ tự tăng dần
    bands: list = field(default_factory=lambda: [
        [0.5, 22000], [1.0, 27000], [2.0, 35000], [3.0, 42000], [5.0, 55000]])
    extra_per_kg: float = 5000.0      # mỗi kg (làm tròn lên) vượt bậc cuối
    oversize_cm: float = 100.0        # cạnh dài nhất vượt ngưỡng này -> phụ phí
    oversize_pct: float = 20.0        # % phụ phí quá khổ
    default_height_cm: float = 10.0   # dùng khi người dùng chưa nhập chiều cao (GIẢ ĐỊNH)

    @classmethod
    def load(cls, path: Path = TARIFF_FILE) -> "Tariff":
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        return cls()

    def save(self, path: Path = TARIFF_FILE):
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


def _num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


def estimate(length_cm, width_cm, height_cm=None, weight_kg=None,
             tariff: Tariff | None = None, use_default_height=True) -> dict:
    """Trả dict gồm KL quy đổi, KL tính cước, cước, và ghi chú nguồn số liệu."""
    t = tariff or Tariff()
    L, W = _num(length_cm), _num(width_cm)
    Hh, Wt = _num(height_cm), _num(weight_kg)
    notes = []
    if L is None or W is None:
        return {"kl_quy_doi": None, "kl_tinh_cuoc": None, "cuoc_vnd": None,
                "ghi_chu": "Thiếu dài/rộng"}
    if Hh is None and use_default_height:
        default_h = _num(t.default_height_cm)
        if default_h is not None:
            Hh = default_h
            notes.append(f"cao mặc định {Hh:g} cm")
    vol = (L * W * Hh / t.divisor) if (Hh and t.divisor and t.divisor > 0) else None
    cands = [x for x in (vol, Wt) if x is not None]
    if not cands:
        return {"kl_quy_doi": None, "kl_tinh_cuoc": None, "cuoc_vnd": None,
                "ghi_chu": "Cần nhập chiều cao hoặc cân nặng"}
    if Wt is None:
        notes.append("chưa có cân nặng thực")
    charge = max(cands)
    valid_bands = []
    for b in (t.bands or []):
        try:
            mk, mp = float(b[0]), float(b[1])
            if math.isfinite(mk) and math.isfinite(mp) and mk > 0 and mp >= 0:
                valid_bands.append((mk, mp))
        except (TypeError, ValueError, IndexError):
            continue
    if not valid_bands:
        notes.append("bảng giá chưa có bậc khối lượng")
        return {"kl_quy_doi": round(vol, 3) if vol else None,
                "kl_tinh_cuoc": round(charge, 3),
                "cuoc_vnd": None,
                "ghi_chu": "; ".join(notes)}
    bands = sorted(valid_bands, key=lambda b: b[0])
    price = None
    for max_kg, p in bands:
        if charge <= max_kg:
            price = p
            break
    if price is None:
        last_kg, last_p = bands[-1]
        price = last_p + math.ceil(charge - last_kg) * t.extra_per_kg
    if max(L, W, Hh or 0) > t.oversize_cm:
        price *= 1 + t.oversize_pct / 100
        notes.append(f"phụ phí quá khổ {t.oversize_pct:g}%")
    return {"kl_quy_doi": round(vol, 3) if vol else None,
            "kl_tinh_cuoc": round(charge, 3),
            "cuoc_vnd": int(round(price, -2)),
            "ghi_chu": "; ".join(notes)}
