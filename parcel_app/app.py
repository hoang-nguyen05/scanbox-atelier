"""ScanBox Atelier — Ứng dụng đo kích thước bưu kiện qua ảnh, gợi ý thùng carton, in nhãn A6 & xuất Excel.

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import importlib.util
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

import cartons as C
import labels as LBL
import measure as M
import pricing as P
import storage as S
import ui_theme as UI
from components import (
    render_batch_print_button,
    render_beep_trigger,
    render_before_after,
    render_parcel_canvas,
    render_slip_actions,
)
from report import build_excel

st.set_page_config(
    page_title="ScanBox Atelier — Đo kích thước bưu kiện",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).parent
REPO_DIR = APP_DIR.parent
S.init_db()
UI.inject_atelier_theme()

PRESET_TOP = "Marker trên nắp hộp"
PRESET_TABLE = "Marker đặt dưới bàn"
PRESET_A4 = "Giấy A4 cạnh hộp"
PRESET_OPTIONS = [PRESET_TOP, PRESET_TABLE, PRESET_A4]

if "tariff" not in st.session_state:
    st.session_state.tariff = P.Tariff.load()

# Xử lý chuyển preset từ nút Demo trước khi widget sidebar khởi tạo
if "_pending_preset" in st.session_state:
    st.session_state["sb_preset"] = st.session_state.pop("_pending_preset")
if "sb_preset" not in st.session_state:
    st.session_state["sb_preset"] = PRESET_TOP


def _discover_models() -> dict[str, str]:
    models_dir = APP_DIR / "models"
    opts: dict[str, str] = {}
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    prefer_onnx = os.environ.get("SCANBOX_PREFER_ONNX", "").lower() in ("1", "true", "yes") or not has_ultralytics
    pt = models_dir / "best.pt"
    onnx = models_dir / "best.onnx"
    if prefer_onnx:
        if onnx.exists():
            opts["best.onnx (ONNX Runtime)"] = str(onnx)
        if has_ultralytics and pt.exists():
            opts["best.pt (PyTorch)"] = str(pt)
    else:
        if pt.exists():
            opts["best.pt (PyTorch)"] = str(pt)
        if onnx.exists():
            opts["best.onnx (ONNX Runtime)"] = str(onnx)
    if models_dir.exists():
        for p in sorted(models_dir.iterdir()):
            if not p.is_file() or str(p) in opts.values():
                continue
            suf = p.suffix.lower()
            if suf == ".onnx":
                opts[f"{p.name} (ONNX Runtime)"] = str(p)
            elif suf == ".pt" and has_ultralytics:
                opts[f"{p.name} (PyTorch)"] = str(p)
    opts["Không dùng (xử lý ảnh cổ điển)"] = ""
    opts["Đường dẫn tuỳ chỉnh..."] = "__custom__"
    return opts


def _discover_demo_images() -> list[dict[str, Any]]:
    """Tìm 4 ảnh mẫu tiêu biểu từ test_irl/ và samples/ cho thanh thử nhanh 1-click."""
    candidates = [
        {
            "path": REPO_DIR / "test_irl" / "demo_pic.jpg",
            "title": "Hộp thực tế (ArUco)",
            "subtitle": "Marker trên nắp · 5 cm",
            "preset": PRESET_TOP,
        },
        {
            "path": REPO_DIR / "test_irl" / "p1.jpg",
            "title": "Bưu kiện P1 (28×25.5)",
            "subtitle": "Ảnh chụp thực tế",
            "preset": PRESET_TOP,
        },
        {
            "path": REPO_DIR / "test_irl" / "A4_test.jpg",
            "title": "Hộp cạnh giấy A4",
            "subtitle": "Vật chuẩn A4 · 21×29.7",
            "preset": PRESET_A4,
        },
        {
            "path": APP_DIR / "samples" / "synthetic_1_aruco.jpg",
            "title": "Mẫu chuẩn 30×20 cm",
            "subtitle": "Ảnh chuẩn ArUco",
            "preset": PRESET_TOP,
        },
    ]
    found: list[dict[str, Any]] = []
    for item in candidates:
        if item["path"].exists():
            found.append(item)
    if len(found) < 4:
        samples_dir = APP_DIR / "samples"
        if samples_dir.exists():
            for p in sorted(samples_dir.glob("*.jpg")):
                if all(p != x["path"] for x in found):
                    found.append({
                        "path": p,
                        "title": p.stem,
                        "subtitle": "Ảnh mẫu samples",
                        "preset": PRESET_A4 if "a4" in p.stem.lower() else PRESET_TOP,
                    })
                if len(found) >= 4:
                    break
    return found[:4]


@st.cache_data(show_spinner=False, max_entries=16)
def _load_demo_thumb_rgb(path_str: str) -> np.ndarray | None:
    img = cv2.imread(path_str)
    if img is None:
        return None
    h, w = img.shape[:2]
    # Cắt khung 4:3 gọn cho dải demo
    target_ratio = 4.0 / 3.0
    cur_ratio = w / max(h, 1)
    if cur_ratio > target_ratio:
        nw = int(h * target_ratio)
        x0 = (w - nw) // 2
        img = img[:, x0 : x0 + nw]
    else:
        nh = int(w / target_ratio)
        y0 = (h - nh) // 2
        img = img[y0 : y0 + nh, :]
    img = cv2.resize(img, (280, 210), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.markdown(
        f'<div class="sb-side-brand">{UI.svg_icon("box", 18, "#C2412D")} ScanBox Atelier</div>'
        '<div class="sb-side-note">Trạm đo kích thước bưu kiện chính xác</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="sb-side-kicker">{UI.svg_icon("ruler", 13)} Chế độ đo nhanh</div>',
        unsafe_allow_html=True,
    )
    preset = st.radio(
        "Chọn cách đặt vật chuẩn",
        PRESET_OPTIONS,
        key="sb_preset",
        label_visibility="collapsed",
        help="Chọn nhanh 1 trong 3 kịch bản đặt vật chuẩn phổ biến nhất.",
    )

    if preset == PRESET_TOP:
        ref_mode = "aruco"
        aruco_cm = st.number_input(
            "Cạnh marker ArUco (cm)",
            1.0,
            50.0,
            float(M.DEFAULT_ARUCO_CM),
            0.1,
            help="Đo cạnh ngoài phần ô đen trên bản in (mặc định 5.0 cm).",
        )
        box_h = 0.0
        st.caption("Đặt mã ArUco trực tiếp lên nắp hộp để đo 2D không bị sai số phối cảnh.")
    elif preset == PRESET_TABLE:
        ref_mode = "aruco"
        aruco_cm = st.number_input(
            "Cạnh marker ArUco (cm)",
            1.0,
            50.0,
            float(M.DEFAULT_ARUCO_CM),
            0.1,
        )
        box_h = st.number_input(
            "Chiều cao hộp (cm)",
            0.0,
            200.0,
            0.0,
            0.5,
            help="Nhập chiều cao thực của hộp để thuật toán 3D bù độ phóng đại phối cảnh.",
        )
    else:
        ref_mode = "a4"
        aruco_cm = float(M.DEFAULT_ARUCO_CM)
        box_h = st.number_input(
            "Chiều cao hộp (cm)",
            0.0,
            200.0,
            0.0,
            0.5,
            help="Giấy A4 (21×29.7 cm) đặt cạnh hộp trên bàn. Nhập chiều cao hộp để bù phối cảnh.",
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.markdown(
        f'<div class="sb-side-kicker">{UI.svg_icon("volume", 13)} Trạm quét nhanh</div>',
        unsafe_allow_html=True,
    )
    auto_save = st.toggle(
        "Tự động lưu sau khi đo",
        value=False,
        key="sb_auto_save",
        help="Đo xong tự động ghi vào bảng thống kê ngay lập tức, phù hợp khi quét nhiều kiện liên tục.",
    )
    beep_enabled = st.toggle(
        "Âm báo xác nhận (Bíp)",
        value=True,
        key="sb_beep_enabled",
        help="Phát tiếng bíp nhẹ bằng Web Audio API mỗi khi lưu kiện thành công.",
    )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    t: P.Tariff = st.session_state.tariff
    use_default_h = True
    with st.expander("Cài đặt nâng cao", expanded=False):
        aruco_dict = st.selectbox("Bộ mã ArUco", list(M.ARUCO_DICTS), index=0)
        use_rectify = st.checkbox(
            "Nắn phối cảnh theo vật chuẩn",
            True,
            help="Dùng 4 góc vật chuẩn để đưa ảnh về góc nhìn thẳng từ trên xuống.",
        )
        model_opts = _discover_models()
        model_choice = st.selectbox(
            "Model tách kiện (YOLOv8-seg)",
            list(model_opts.keys()),
            index=0,
            help="Hỗ trợ trực tiếp best.pt (PyTorch), best.onnx (ONNX Runtime) hoặc xử lý ảnh cổ điển.",
        )
        if model_opts[model_choice] == "__custom__":
            yolo_path = st.text_input("Đường dẫn model (.pt / .onnx)", "")
        else:
            yolo_path = model_opts[model_choice]

        st.markdown("<hr style='margin:10px 0;border:none;border-top:1px solid #DDD6C7'>", unsafe_allow_html=True)
        show_fee = st.checkbox(
            "Ước lượng cước (bảng giá giả định)",
            False,
            help="Bật để nhập chiều cao/cân nặng và tính cước minh hoạ.",
        )
        if show_fee:
            st.caption("Bảng giá giả định phục vụ minh hoạ, không phải giá chính thức của hãng vận chuyển.")
            t.divisor = st.number_input("Hệ số chia KL quy đổi", 1000.0, 10000.0, float(t.divisor), 500.0)
            bands_init = pd.DataFrame(t.bands, columns=["KL tối đa (kg)", "Giá (VNĐ)"])
            bands_init["KL tối đa (kg)"] = pd.to_numeric(bands_init["KL tối đa (kg)"], errors="coerce")
            bands_init["Giá (VNĐ)"] = pd.to_numeric(bands_init["Giá (VNĐ)"], errors="coerce")
            bands_df = st.data_editor(
                bands_init,
                column_config={
                    "KL tối đa (kg)": st.column_config.NumberColumn("KL tối đa (kg)", min_value=0.01, step=0.5),
                    "Giá (VNĐ)": st.column_config.NumberColumn("Giá (VNĐ)", min_value=0.0, step=1000.0),
                },
                num_rows="dynamic",
                key="bands",
                hide_index=True,
            )
            bands = []
            for a, b in bands_df.dropna().values.tolist():
                try:
                    fa, fb = float(a), float(b)
                    if fa > 0 and fb >= 0:
                        bands.append([fa, fb])
                except (TypeError, ValueError):
                    continue
            t.bands = sorted(bands)
            t.extra_per_kg = st.number_input("Mỗi kg vượt bậc cuối (VNĐ)", 0.0, 1e6, float(t.extra_per_kg), 1000.0)
            t.oversize_cm = st.number_input("Ngưỡng quá khổ (cm)", 10.0, 500.0, float(t.oversize_cm), 5.0)
            t.oversize_pct = st.number_input("Phụ phí quá khổ (%)", 0.0, 200.0, float(t.oversize_pct), 5.0)
            if st.button("Lưu bảng giá mặc định"):
                t.save()
                st.success("Đã lưu tariff.json.")
            use_default_h = st.checkbox("Dùng chiều cao mặc định khi chưa nhập", True)
            t.default_height_cm = st.number_input(
                "Chiều cao mặc định (cm)",
                1.0,
                300.0,
                float(t.default_height_cm),
                1.0,
                disabled=not use_default_h,
            )

PARAMS = dict(
    ref_mode=ref_mode,
    aruco_dict=aruco_dict,
    aruco_cm=float(aruco_cm),
    use_rectify=use_rectify,
    yolo_model=yolo_path or None,
    box_height_cm=float(box_h) or None,
)


_MEASURE_CACHE_MAX = 6 if os.environ.get("SCANBOX_LOW_MEM", "").lower() in ("1", "true", "yes") else 120


@st.cache_data(show_spinner=False, max_entries=_MEASURE_CACHE_MAX)
def run_measure(data: bytes, params: tuple, roi: tuple | None):
    img = M.imread_bytes(data)
    focal_35mm = M.extract_focal_length_35mm(data)
    r = M.measure(img, roi=roi, focal_length_35mm=focal_35mm, **dict(params))
    return img, r


def to_record(
    r: M.MeasureResult,
    name: str,
    source: str,
    height=None,
    weight=None,
    waybill: str | None = None,
    image_hash: str = "",
    length_override: float | None = None,
    width_override: float | None = None,
    angle_override: float | None = None,
    thumb_path: str = "",
) -> dict[str, Any]:
    wb = (waybill if waybill is not None else (r.waybill_code or "")).strip()
    l_cm = length_override if length_override is not None else r.length_cm
    w_cm = width_override if width_override is not None else r.width_cm
    ang = angle_override if angle_override is not None else r.angle_deg
    h_val = float(height) if (height is not None and float(height) > 0) else None
    carton_short = C.format_carton_short(l_cm, w_cm, h_val)
    return {
        "ma_van_don": wb,
        "ten_anh": name,
        "nguon": source,
        "thoi_gian": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "vat_chuan": r.reference,
        "phuong_phap": (r.method + " (chỉnh 4 góc)") if (length_override is not None and r.method) else r.method,
        "nan_phoi_canh": "Có" if r.rectified else "Không",
        "px_per_cm": r.px_per_cm,
        "goc_nghieng": ang,
        "dai_cm": l_cm,
        "rong_cm": w_cm,
        "cao_cm": h_val,
        "can_nang_kg": float(weight) if (weight is not None and float(weight) > 0) else None,
        "loi": r.error or "",
        "canh_bao": "; ".join(r.warnings),
        "image_hash": image_hash,
        "thumb_path": thumb_path,
        "carton_size": carton_short,
    }


def with_fees(records: list[dict], fee_on: bool) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "ma_van_don" not in df.columns:
        df["ma_van_don"] = ""
    if "carton_size" not in df.columns:
        df["carton_size"] = ""
    # Điền cỡ thùng gợi ý cho các bản ghi cũ chưa có
    df["carton_size"] = [
        (cs if cs else C.format_carton_short(l_cm, w_cm, None if pd.isna(h_cm) else h_cm))
        for cs, l_cm, w_cm, h_cm in zip(
            df["carton_size"],
            df["dai_cm"],
            df["rong_cm"],
            df["cao_cm"] if "cao_cm" in df.columns else [None] * len(df),
        )
    ]
    if fee_on:
        fees = [
            P.estimate(
                row.dai_cm,
                row.rong_cm,
                row.cao_cm,
                row.can_nang_kg,
                st.session_state.tariff,
                use_default_h,
            )
            for row in df.itertuples()
        ]
        df = pd.concat([df, pd.DataFrame(fees)], axis=1)
    else:
        df["ghi_chu"] = ""
    df["ghi_chu"] = [
        ";  ".join(x for x in (a, b, c) if x)
        for a, b, c in zip(df["loi"], df["canh_bao"], df["ghi_chu"])
    ]
    df.insert(0, "stt", range(1, len(df) + 1))
    return df


# Đọc dữ liệu thực từ SQLite ở đầu mỗi lượt chạy để đồng bộ với F5 & Mobile App
records = S.load_records()
existing_hashes = {rec.get("image_hash") for rec in records if rec.get("image_hash")}

# Phát âm báo nhẹ nếu vừa lưu kiện thành công
beep_nonce = st.session_state.pop("_trigger_beep", None)
if beep_nonce and beep_enabled:
    render_beep_trigger(beep_nonce, key="sb_beep_live")


def show_one(data: bytes, name: str, source: str, key: str) -> None:
    img_hash = hashlib.md5(data).hexdigest()[:12]
    roi_state_key = f"roi_val_{key}"
    quad_state_key = f"quad_val_{key}"
    nonce_state_key = f"nonce_{key}"

    active_roi = st.session_state.get(roi_state_key)
    custom_quad = st.session_state.get(quad_state_key)

    with st.spinner("Đang phân tích và đo kích thước..."):
        orig_bgr, r = run_measure(data, tuple(sorted(PARAMS.items())), active_roi)

    if orig_bgr is None:
        st.error("Không thể giải mã tệp ảnh này.")
        return

    # Tính kích thước hiệu lực (tự động hoặc đã tinh chỉnh 4 đỉnh bằng tay)
    eff_L = r.length_cm
    eff_W = r.width_cm
    eff_ang = r.angle_deg
    eff_quad = r.box_points
    is_manual_quad = False

    if r.ok and custom_quad is not None:
        try:
            q_arr = np.asarray(custom_quad, dtype=np.float32)
            eff_L, eff_W, eff_ang = M.measure_from_quad(
                q_arr,
                homography_matrix=r.homography_matrix,
                px_per_cm=r.px_per_cm,
                work_px_per_cm=r.work_px_per_cm,
                scale_factor=r.scale_factor,
            )
            eff_quad = q_arr
            is_manual_quad = True
        except Exception:
            st.session_state.pop(quad_state_key, None)

    # Tự động lưu khi bật chế độ Trạm quét nhanh
    if auto_save and r.ok and img_hash not in existing_hashes:
        ann_for_thumb = (
            M._draw_measurement_overlay(orig_bgr, eff_quad, r.ref_points, eff_L, eff_W)
            if (is_manual_quad and eff_quad is not None)
            else r.annotated
        )
        thumb_name = S.save_thumbnail(ann_for_thumb if ann_for_thumb is not None else orig_bgr)
        rec = to_record(
            r,
            name,
            source,
            height=float(box_h) or None,
            image_hash=img_hash,
            length_override=eff_L if is_manual_quad else None,
            width_override=eff_W if is_manual_quad else None,
            angle_override=eff_ang if is_manual_quad else None,
            thumb_path=thumb_name,
        )
        S.add_record(rec)
        existing_hashes.add(img_hash)
        st.session_state["_flash_msg"] = f"Trạm quét nhanh: đã tự động lưu {name} ({eff_L:.1f} × {eff_W:.1f} cm)."
        st.session_state["_trigger_beep"] = f"{img_hash}_{datetime.now().timestamp()}"
        st.rerun()

    col_img, col_info = st.columns([5.6, 4.4], gap="large")

    with col_img:
        view_mode = st.segmented_control(
            "Chế độ xem ảnh",
            options=["Khung đo", "Top-down", "Trước / Sau"],
            default="Khung đo",
            key=f"view_mode_{key}",
            label_visibility="collapsed",
        ) or "Khung đo"

        if view_mode == "Khung đo":
            state_sig = f"{active_roi}|{is_manual_quad}|{eff_L}|{eff_W}"
            action = render_parcel_canvas(
                img_bgr=orig_bgr,
                box_points=eff_quad,
                ref_points=r.ref_points,
                homography_matrix=r.homography_matrix,
                px_per_cm=r.px_per_cm,
                work_px_per_cm=r.work_px_per_cm,
                scale_factor=r.scale_factor,
                length_cm=eff_L,
                width_cm=eff_W,
                roi=active_roi,
                has_override=bool(active_roi is not None or is_manual_quad),
                img_sig=img_hash,
                state_sig=state_sig,
                key=f"canvas_{key}",
            )
            if action and action.get("nonce") != st.session_state.get(nonce_state_key):
                st.session_state[nonce_state_key] = action.get("nonce")
                atype = action.get("type")
                if atype == "quad" and action.get("points"):
                    st.session_state[quad_state_key] = action["points"]
                    st.rerun()
                elif atype == "roi" and action.get("roi"):
                    roi_t = tuple(float(v) for v in action["roi"])
                    st.session_state[roi_state_key] = roi_t
                    st.session_state.pop(quad_state_key, None)
                    st.rerun()
                elif atype == "reset":
                    st.session_state.pop(roi_state_key, None)
                    st.session_state.pop(quad_state_key, None)
                    st.rerun()
        elif view_mode == "Top-down":
            if r.rectified_annotated is not None:
                rect_vis = r.rectified_annotated
                if is_manual_quad and r.homography_matrix is not None and eff_quad is not None:
                    # Chiếu 4 điểm chỉnh tay sang ảnh top-down để phản ánh tức thì
                    q_rect = cv2.perspectiveTransform(
                        np.asarray(eff_quad, dtype=np.float32).reshape(-1, 1, 2),
                        r.homography_matrix,
                    ).reshape(4, 2)
                    rect_base = cv2.warpPerspective(
                        orig_bgr,
                        r.homography_matrix,
                        (rect_vis.shape[1], rect_vis.shape[0]),
                    )
                    rect_vis = M._draw_measurement_overlay(rect_base, q_rect, None, eff_L, eff_W)
                st.image(
                    cv2.cvtColor(rect_vis, cv2.COLOR_BGR2RGB),
                    caption="Ảnh đã nắn phẳng phối cảnh theo vật chuẩn (góc nhìn thẳng Top-down).",
                    width="stretch",
                )
            else:
                st.info("Ảnh này chưa bật hoặc không nắn được phối cảnh Top-down. Hãy bật 'Nắn phối cảnh' trong Cài đặt nâng cao.")
                if r.annotated is not None:
                    st.image(cv2.cvtColor(r.annotated, cv2.COLOR_BGR2RGB), width="stretch")
        else:
            after_bgr = (
                M._draw_measurement_overlay(orig_bgr, eff_quad, r.ref_points, eff_L, eff_W)
                if (r.ok and is_manual_quad and eff_quad is not None)
                else (r.annotated if r.annotated is not None else orig_bgr)
            )
            render_before_after(orig_bgr, after_bgr, key=f"ba_{key}")
            st.caption("Kéo thanh chia giữa sang trái hoặc phải để so sánh trực tiếp ảnh gốc và khung đo.")

    with col_info:
        if not r.ok:
            st.error(r.error or "Không đo được ảnh này.")
            st.caption("Mẹo: chuyển công cụ trên ảnh sang 'Khoanh vùng ROI' để khoanh trực tiếp kiện hàng nếu nền phức tạp.")
            return

        h_input = float(box_h)
        wt_input = 0.0
        if show_fee:
            c_hw1, c_hw2 = st.columns(2)
            h_input = c_hw1.number_input(
                "Chiều cao (cm)",
                0.0,
                500.0,
                float(box_h),
                0.5,
                key=f"h_{key}",
            )
            wt_input = c_hw2.number_input(
                "Cân nặng thực (kg)",
                0.0,
                1000.0,
                0.0,
                0.1,
                key=f"w_{key}",
            )

        h_for_slip = h_input if h_input > 0 else None
        carton_rec = C.suggest_carton(eff_L, eff_W, h_for_slip)

        meta_items = [
            f"Vật chuẩn: {r.reference or '—'}",
            f"Tách: {r.method or '—'}",
            f"Góc: {eff_ang}°",
            f"{r.px_per_cm} px/cm",
        ]
        if r.focal_length_35mm:
            meta_items.append(f"EXIF {r.focal_length_35mm:g}mm")

        slip_html = UI.render_parcel_slip_html(
            name=name,
            length_cm=float(eff_L),
            width_cm=float(eff_W),
            height_cm=h_for_slip,
            quality_grade=r.quality_grade,
            quality_score=r.quality_score,
            quality_reasons=r.quality_reasons,
            carton=carton_rec,
            meta_items=meta_items,
            warnings=r.warnings,
            is_manual_quad=is_manual_quad,
        )
        st.markdown(slip_html, unsafe_allow_html=True)

        waybill_val = st.text_input(
            "Mã vận đơn (tự đọc mã vạch / QR hoặc nhập tay)",
            value=r.waybill_code or "",
            key=f"wb_{key}",
            placeholder="Ví dụ: VN2026000189",
        )

        # Hành động Copy nhanh 1-click & In nhãn nhiệt A6
        copy_str = UI.format_copy_dimensions(float(eff_L), float(eff_W), h_for_slip)
        preview_rec = to_record(
            r,
            name,
            source,
            height=h_for_slip,
            weight=wt_input,
            waybill=waybill_val,
            image_hash=img_hash,
            length_override=eff_L if is_manual_quad else None,
            width_override=eff_W if is_manual_quad else None,
            angle_override=eff_ang if is_manual_quad else None,
        )
        label_html = LBL.render_a6_label_html(preview_rec)
        render_slip_actions(copy_str, label_html, key=f"actions-{key}")

        if show_fee:
            fee = P.estimate(eff_L, eff_W, h_input, wt_input, st.session_state.tariff, use_default_h)
            if fee["cuoc_vnd"] is not None:
                st.metric("Cước ước tính (giả định)", f"{fee['cuoc_vnd']:,} đ".replace(",", "."))
                st.caption(
                    f"KL quy đổi: {fee['kl_quy_doi']} kg · KL tính cước: {fee['kl_tinh_cuoc']} kg"
                    + (f" · {fee['ghi_chu']}" if fee["ghi_chu"] else "")
                )
            else:
                st.info(fee["ghi_chu"])

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        already_added = img_hash in existing_hashes
        if already_added:
            st.button("Đã lưu trong bảng thống kê", key=f"add_{key}", disabled=True, use_container_width=True)
            st.caption("Kiện hàng này đã có trong bảng thống kê (xoá dòng tương ứng nếu muốn lưu lại).")
        else:
            if st.button("Lưu vào bảng thống kê", key=f"add_{key}", type="primary", use_container_width=True):
                ann_for_thumb = (
                    M._draw_measurement_overlay(orig_bgr, eff_quad, r.ref_points, eff_L, eff_W)
                    if (is_manual_quad and eff_quad is not None)
                    else r.annotated
                )
                thumb_name = S.save_thumbnail(ann_for_thumb if ann_for_thumb is not None else orig_bgr)
                preview_rec["thumb_path"] = thumb_name
                S.add_record(preview_rec)
                st.session_state["_flash_msg"] = f"Đã lưu phiếu đo {name} ({eff_L:.1f} × {eff_W:.1f} cm)."
                st.session_state["_trigger_beep"] = f"{img_hash}_{datetime.now().timestamp()}"
                st.rerun()


# ------------------------------------------------------------------ MASTHEAD
station_badge = (
    f'<span class="sb-pill sb-pill-pine">{UI.svg_icon("check", 13, "#285943")} Trạm quét tự lưu</span>'
    if auto_save
    else ""
)
masthead_html = "\n".join(
    line.strip()
    for line in f"""
    <div class="sb-masthead">
      <div>
        <div class="sb-brand-eyebrow"><span class="sb-brand-dot"></span>HỆ THỐNG ĐO BƯU KIỆN QUANG HỌC</div>
        <h1 class="sb-brand-title">ScanBox Atelier</h1>
        <p class="sb-brand-sub">Đặt vật chuẩn (ArUco hoặc giấy A4) cùng mặt phẳng với kiện hàng, chụp thẳng từ trên xuống và tinh chỉnh 4 góc trực tiếp khi cần.</p>
      </div>
      <div class="sb-masthead-meta">
        {station_badge}
        <span class="sb-pill">{UI.svg_icon("ruler", 13)} {html.escape(preset)}</span>
        <span class="sb-pill">{UI.svg_icon("table", 13)} {len(records)} kiện đã lưu</span>
      </div>
    </div>
    """.splitlines()
    if line.strip()
)
st.markdown(masthead_html, unsafe_allow_html=True)

flash = st.session_state.pop("_flash_msg", None)
if flash:
    st.success(flash)

# ------------------------------------------------------------------ TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "Đo ảnh đơn",
    "Đo hàng loạt",
    "Webcam",
    f"Bảng thống kê ({len(records)})",
])

# ------------------------------------------------------------------ TAB 1: ĐO ẢNH ĐƠN
with tab1:
    f = st.file_uploader(
        "Tải ảnh bưu kiện (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="single",
    )

    # Thanh Ảnh mẫu thử nhanh (1-click Demo Strip)
    demos = _discover_demo_images()
    if demos:
        st.markdown(
            f'<div class="sb-demo-head">{UI.svg_icon("image", 13)} Ảnh mẫu thử nhanh (1 chạm)</div>',
            unsafe_allow_html=True,
        )
        dcols = st.columns(len(demos), gap="small")
        for idx, item in enumerate(demos):
            with dcols[idx]:
                thumb_rgb = _load_demo_thumb_rgb(str(item["path"]))
                if thumb_rgb is not None:
                    st.image(thumb_rgb, width="stretch")
                st.markdown(
                    f'<div class="sb-demo-caption">{html.escape(item["title"])}</div>'
                    f'<div class="sb-demo-sub">{html.escape(item["subtitle"])}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Đo mẫu này", key=f"demo_btn_{idx}", use_container_width=True):
                    st.session_state["_active_demo"] = {
                        "path": str(item["path"]),
                        "name": item["path"].name,
                    }
                    if item["preset"] != st.session_state.get("sb_preset"):
                        st.session_state["_pending_preset"] = item["preset"]
                    st.rerun()

    # Nếu người dùng upload file mới thì ưu tiên file upload và xoá demo đang mở
    active_data: bytes | None = None
    active_name: str = ""
    active_source: str = "Ảnh đơn"
    if f is not None:
        raw = f.getvalue()
        up_sig = hashlib.md5(raw).hexdigest()[:10]
        if st.session_state.get("_last_upload_sig") != up_sig:
            st.session_state["_last_upload_sig"] = up_sig
            st.session_state.pop("_active_demo", None)
        if "_active_demo" not in st.session_state:
            active_data = raw
            active_name = f.name
    if active_data is None and "_active_demo" in st.session_state:
        demo_info = st.session_state["_active_demo"]
        dp = Path(demo_info["path"])
        if dp.exists():
            active_data = dp.read_bytes()
            active_name = demo_info["name"]
            active_source = "Ảnh mẫu"

    if active_data is not None:
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        show_one(active_data, active_name, active_source, "single_" + hashlib.md5(active_data).hexdigest()[:8])

# ------------------------------------------------------------------ TAB 2: ĐO HÀNG LOẠT
with tab2:
    files = st.file_uploader(
        "Chọn nhiều ảnh bưu kiện để đo theo lô",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="batch",
    )
    if files:
        st.caption(f"Đã chọn {len(files)} ảnh. Hệ thống sẽ tự động tạo thumbnail đối chiếu và gợi ý cỡ thùng carton cho từng kiện.")
        if st.button("Đo tất cả và lưu vào bảng", type="primary"):
            prog = st.progress(0.0)
            results = []
            added_cnt = 0
            skipped_cnt = 0
            seen_now = set(existing_hashes)
            for i, fl in enumerate(files):
                raw = fl.getvalue()
                ih = hashlib.md5(raw).hexdigest()[:12]
                orig_bgr, r = run_measure(raw, tuple(sorted(PARAMS.items())), None)
                ann_rgb = cv2.cvtColor(r.annotated, cv2.COLOR_BGR2RGB) if r.annotated is not None else None
                if ih not in seen_now:
                    thumb_name = S.save_thumbnail(r.annotated if r.annotated is not None else orig_bgr)
                    S.add_record(
                        to_record(
                            r,
                            fl.name,
                            "Hàng loạt",
                            height=float(box_h) or None,
                            image_hash=ih,
                            thumb_path=thumb_name,
                        )
                    )
                    seen_now.add(ih)
                    added_cnt += 1
                else:
                    skipped_cnt += 1
                results.append((fl.name, r, ann_rgb))
                prog.progress((i + 1) / len(files))
            st.session_state["_batch_preview"] = results
            n_ok = sum(r.ok for _, r, _ in results)
            msg = f"Hoàn tất: {n_ok}/{len(files)} ảnh đo đạt. Đã lưu {added_cnt} kiện mới"
            if skipped_cnt:
                msg += f" (bỏ qua {skipped_cnt} ảnh trùng)"
            msg += "."
            st.session_state["_flash_msg"] = msg
            if added_cnt > 0:
                st.session_state["_trigger_beep"] = f"batch_{datetime.now().timestamp()}"
            st.rerun()

    preview = st.session_state.get("_batch_preview")
    if preview:
        cols = st.columns(3, gap="medium")
        for i, (name, r, ann_rgb) in enumerate(preview):
            with cols[i % 3]:
                if ann_rgb is not None:
                    st.image(ann_rgb, width="stretch")
                wb_txt = f" · Mã: {r.waybill_code}" if r.waybill_code else ""
                carton_txt = f" · {C.format_carton_short(r.length_cm, r.width_cm, box_h or None)}" if r.ok else ""
                st.caption(
                    f"**{name}**: "
                    + (f"{r.length_cm:.1f} × {r.width_cm:.1f} cm{carton_txt}{wb_txt}" if r.ok else f"Lỗi: {r.error}")
                )

# ------------------------------------------------------------------ TAB 3: WEBCAM
with tab3:
    st.caption("Chụp một khung hình trực tiếp từ webcam để đo tức thì với đầy đủ công cụ tinh chỉnh 4 góc và in nhãn A6.")
    shot = st.camera_input("Khung hình webcam")
    if shot is not None:
        data = shot.getvalue()
        show_one(data, f"webcam_{datetime.now():%H%M%S}.jpg", "Webcam", "cam_" + hashlib.md5(data).hexdigest()[:8])

# ------------------------------------------------------------------ TAB 4: BẢNG THỐNG KÊ HỢP NHẤT
with tab4:
    if not records:
        st.info("Chưa có phiếu đo nào được lưu. Đo ảnh ở tab Đo ảnh đơn, Hàng loạt hoặc từ ứng dụng ScanBox Pocket trên điện thoại.")
        if st.button("Làm mới dữ liệu", key="refresh_empty"):
            st.rerun()
    else:
        df_all = with_fees(records, show_fee)
        ok_all = df_all[df_all["dai_cm"].notna()]

        # Hàng chỉ số KPI tối giản
        kpi_cols = st.columns(5 if show_fee else 4, gap="small")
        kpi_cols[0].metric("Tổng số kiện", len(df_all))
        kpi_cols[1].metric("Đo đạt", len(ok_all))
        kpi_cols[2].metric("Dài TB", f"{ok_all['dai_cm'].mean():.1f} cm" if len(ok_all) else "—")
        kpi_cols[3].metric("Rộng TB", f"{ok_all['rong_cm'].mean():.1f} cm" if len(ok_all) else "—")
        if show_fee:
            total_fee = int(pd.to_numeric(ok_all["cuoc_vnd"], errors="coerce").fillna(0).sum())
            kpi_cols[4].metric("Tổng cước (giả định)", f"{total_fee:,} đ".replace(",", "."))

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        # Thanh tìm kiếm & lọc
        f1, f2, f3 = st.columns([2.4, 1.2, 1.0], gap="small")
        search_q = f1.text_input(
            "Tìm kiếm mã vận đơn hoặc tên ảnh",
            placeholder="Nhập mã vận đơn hoặc tên tệp ảnh...",
            label_visibility="collapsed",
            key="tbl_search",
        ).strip().lower()
        all_sources = ["Tất cả"] + sorted({str(r.get("nguon") or "") for r in records if r.get("nguon")})
        source_filter = f2.selectbox("Lọc theo nguồn", all_sources, label_visibility="collapsed", key="tbl_source")
        status_filter = f3.selectbox("Trạng thái", ["Tất cả trạng thái", "Đạt", "Lỗi"], label_visibility="collapsed", key="tbl_status")

        # Áp dụng lọc trên danh sách bản ghi gốc
        filtered_indices: list[int] = []
        for idx, rec in enumerate(records):
            if search_q:
                hay = f"{rec.get('ma_van_don', '')} {rec.get('ten_anh', '')} {rec.get('carton_size', '')}".lower()
                if search_q not in hay:
                    continue
            if source_filter != "Tất cả" and (rec.get("nguon") or "") != source_filter:
                continue
            is_ok = rec.get("dai_cm") is not None
            if status_filter == "Đạt" and not is_ok:
                continue
            if status_filter == "Lỗi" and is_ok:
                continue
            filtered_indices.append(idx)

        filtered_records = [records[i] for i in filtered_indices]
        df_filtered = df_all.iloc[filtered_indices].reset_index(drop=True) if filtered_indices else df_all.iloc[0:0]

        # MỘT BẢNG DUY NHẤT (hợp nhất chỉnh sửa + hiển thị đầy đủ) kết hợp khung đối chiếu Thumbnail
        col_tbl, col_insp = st.columns([7.1, 2.9], gap="medium")

        selected_delete_ids: list[int] = []
        with col_tbl:
            st.markdown(
                f'<div class="sb-section-label">{UI.svg_icon("table", 13)} Sổ lưu trữ phiếu đo ({len(filtered_records)}/{len(records)}) — chỉnh sửa trực tiếp</div>',
                unsafe_allow_html=True,
            )
            if not filtered_records:
                st.info("Không có bản ghi nào khớp với điều kiện tìm kiếm / lọc.")
            else:
                tbl = df_filtered.copy()
                tbl.insert(0, "_xoa", False)
                display_cols = [
                    "_xoa",
                    "stt",
                    "ma_van_don",
                    "ten_anh",
                    "nguon",
                    "dai_cm",
                    "rong_cm",
                ]
                if show_fee:
                    display_cols += ["cao_cm", "can_nang_kg", "cuoc_vnd"]
                display_cols += ["carton_size", "vat_chuan", "thoi_gian", "ghi_chu"]
                display_cols = [c for c in display_cols if c in tbl.columns]

                disabled_cols = [
                    c for c in display_cols
                    if c not in {"_xoa", "ma_van_don", "dai_cm", "rong_cm", "cao_cm", "can_nang_kg"}
                ]
                ids_sig = hashlib.md5(
                    ",".join(str(r["id"]) for r in filtered_records).encode()
                ).hexdigest()[:8]

                edited = st.data_editor(
                    tbl[display_cols],
                    column_config={
                        "_xoa": st.column_config.CheckboxColumn("Xoá", default=False, width="small"),
                        "stt": st.column_config.NumberColumn("STT", width="small"),
                        "ma_van_don": st.column_config.TextColumn("Mã vận đơn"),
                        "ten_anh": st.column_config.TextColumn("Tên ảnh"),
                        "nguon": st.column_config.TextColumn("Nguồn", width="small"),
                        "dai_cm": st.column_config.NumberColumn("Dài (cm)", format="%.1f", min_value=0.1),
                        "rong_cm": st.column_config.NumberColumn("Rộng (cm)", format="%.1f", min_value=0.1),
                        "cao_cm": st.column_config.NumberColumn("Cao (cm)", format="%.1f", min_value=0.0),
                        "can_nang_kg": st.column_config.NumberColumn("Nặng (kg)", format="%.2f", min_value=0.0),
                        "cuoc_vnd": st.column_config.NumberColumn("Cước (đ)", format="%d"),
                        "carton_size": st.column_config.TextColumn("Cỡ thùng"),
                        "vat_chuan": st.column_config.TextColumn("Vật chuẩn", width="small"),
                        "thoi_gian": st.column_config.TextColumn("Thời gian"),
                        "ghi_chu": st.column_config.TextColumn("Ghi chú"),
                    },
                    disabled=disabled_cols,
                    hide_index=True,
                    width="stretch",
                    key=f"unified_editor_{show_fee}_{ids_sig}",
                )

                # Đồng bộ thay đổi trực tiếp xuống SQLite
                any_db_updated = False
                for i, row in edited.iterrows():
                    rec = filtered_records[i]
                    if bool(row["_xoa"]):
                        selected_delete_ids.append(int(rec["id"]))
                    changes: dict[str, Any] = {}
                    new_wb = "" if pd.isna(row["ma_van_don"]) else str(row["ma_van_don"]).strip()
                    if new_wb != (rec.get("ma_van_don") or ""):
                        changes["ma_van_don"] = new_wb
                        rec["ma_van_don"] = new_wb
                    num_editable = ["dai_cm", "rong_cm"] + (["cao_cm", "can_nang_kg"] if show_fee else [])
                    dims_changed = False
                    for c in num_editable:
                        if c not in edited.columns:
                            continue
                        v = row[c]
                        new_val = None if pd.isna(v) else float(v)
                        old_val = rec.get(c)
                        if new_val != old_val:
                            changes[c] = new_val
                            rec[c] = new_val
                            if c in {"dai_cm", "rong_cm", "cao_cm"}:
                                dims_changed = True
                    if dims_changed:
                        new_cs = C.format_carton_short(rec.get("dai_cm"), rec.get("rong_cm"), rec.get("cao_cm"))
                        changes["carton_size"] = new_cs
                        rec["carton_size"] = new_cs
                    if changes:
                        S.update_record(int(rec["id"]), changes)
                        any_db_updated = True
                if any_db_updated:
                    st.rerun()

        with col_insp:
            st.markdown(
                f'<div class="sb-section-label">{UI.svg_icon("image", 13)} Ảnh đối chiếu nhanh</div>',
                unsafe_allow_html=True,
            )
            if filtered_records:
                opt_labels = [
                    f"#{df_filtered.iloc[i]['stt']} · {(r.get('ma_van_don') or r.get('ten_anh') or 'Kiện')}"
                    for i, r in enumerate(filtered_records)
                ]
                pick_idx = st.selectbox(
                    "Chọn kiện để xem ảnh",
                    options=list(range(len(filtered_records))),
                    index=len(filtered_records) - 1,
                    format_func=lambda idx: opt_labels[idx],
                    label_visibility="collapsed",
                    key="thumb_inspector_pick",
                )
                picked = filtered_records[pick_idx]
                tpath = S.resolve_thumb_path(picked.get("thumb_path"))
                if tpath is not None and tpath.exists():
                    st.image(str(tpath), width="stretch")
                else:
                    st.markdown(
                        '<div class="sb-inspector-card" style="text-align:center;color:#6B665D;padding:24px 12px">'
                        f'{UI.svg_icon("box", 28, "#C7BEAD")}'
                        '<div style="font-size:0.8rem;margin-top:6px">Chưa có ảnh thumbnail cho bản ghi cũ này.</div>'
                        "</div>",
                        unsafe_allow_html=True,
                    )
                dim_txt = (
                    f"{picked['dai_cm']:.1f} × {picked['rong_cm']:.1f} cm"
                    if (picked.get("dai_cm") is not None and picked.get("rong_cm") is not None)
                    else "Lỗi đo"
                )
                cs_txt = picked.get("carton_size") or C.format_carton_short(
                    picked.get("dai_cm"), picked.get("rong_cm"), picked.get("cao_cm")
                )
                insp_html = "\n".join(
                    line.strip()
                    for line in f"""
                    <div class="sb-inspector-card" style="margin-top:8px">
                      <div style="font-family:var(--sb-font-mono);font-size:1.05rem;font-weight:600">{html.escape(dim_txt)}</div>
                      <div style="font-size:0.8rem;color:#6B665D;margin-top:4px">
                        Mã đơn: <strong style="color:#1B1A17">{html.escape(str(picked.get('ma_van_don') or '—'))}</strong><br>
                        Cỡ thùng: <strong style="color:#285943">{html.escape(str(cs_txt or '—'))}</strong><br>
                        Nguồn: {html.escape(str(picked.get('nguon') or '—'))} · {html.escape(str(picked.get('thoi_gian') or ''))}
                      </div>
                    </div>
                    """.splitlines()
                    if line.strip()
                )
                st.markdown(insp_html, unsafe_allow_html=True)
                if picked.get("dai_cm") is not None and picked.get("rong_cm") is not None:
                    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
                    render_slip_actions(
                        UI.format_copy_dimensions(float(picked["dai_cm"]), float(picked["rong_cm"]), picked.get("cao_cm")),
                        LBL.render_a6_label_html(picked),
                        key=f"insp_act_{picked['id']}",
                    )

        # Cụm nút xuất dữ liệu, in lô nhãn A6 & quản trị bảng
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        valid_filtered = [r for r in filtered_records if r.get("dai_cm") is not None and r.get("rong_cm") is not None]
        a1, a2, a3, a4, a5 = st.columns([1.7, 1.8, 1.6, 1.25, 1.25], gap="small")
        with a1:
            export_df = df_filtered if len(df_filtered) else df_all
            st.download_button(
                "Xuất Excel",
                build_excel(export_df, st.session_state.tariff if show_fee else None),
                file_name=f"thong_ke_buu_kien_{datetime.now():%Y%m%d_%H%M}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True,
            )
        with a2:
            if valid_filtered:
                batch_html = LBL.render_a6_batch_html(valid_filtered)
                render_batch_print_button(batch_html, len(valid_filtered), key=f"batch_print_{len(valid_filtered)}")
            else:
                st.button("In lô A6 (0)", disabled=True, use_container_width=True)
        with a3:
            if st.button(
                f"Xoá chọn ({len(selected_delete_ids)})",
                disabled=not selected_delete_ids,
                use_container_width=True,
            ):
                n_del = S.delete_records(selected_delete_ids)
                st.session_state["_flash_msg"] = f"Đã xoá {n_del} phiếu đo và ảnh thu nhỏ tương ứng."
                st.rerun()
        with a4:
            if st.button("Xoá hết", use_container_width=True):
                S.clear_records()
                st.session_state.pop("_batch_preview", None)
                st.session_state["_flash_msg"] = "Đã làm sạch toàn bộ sổ lưu trữ."
                st.rerun()
        with a5:
            if st.button("Làm mới", use_container_width=True):
                st.rerun()

        # Biểu đồ phân bố kích thước tối giản (Altair bảng màu ScanBox Atelier)
        ok_filtered = df_filtered[df_filtered["dai_cm"].notna() & df_filtered["rong_cm"].notna()]
        if len(ok_filtered) >= 1:
            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            st.markdown(
                f'<div class="sb-section-label">{UI.svg_icon("ruler", 13)} Phân bố kích thước & cỡ thùng carton</div>',
                unsafe_allow_html=True,
            )
            ch1, ch2 = st.columns([3, 2], gap="medium")
            with ch1:
                plot_df = ok_filtered[["ten_anh", "ma_van_don", "dai_cm", "rong_cm", "carton_size"]].copy()
                plot_df["tier"] = plot_df["carton_size"].apply(
                    lambda s: str(s).split(" ")[0] if s else "Khác"
                )
                scatter = (
                    alt.Chart(plot_df)
                    .mark_circle(size=95, opacity=0.88, stroke="#FFFEFB", strokeWidth=1.2)
                    .encode(
                        x=alt.X("dai_cm:Q", title="Chiều dài (cm)", scale=alt.Scale(zero=False, padding=2)),
                        y=alt.Y("rong_cm:Q", title="Chiều rộng (cm)", scale=alt.Scale(zero=False, padding=2)),
                        color=alt.Color(
                            "tier:N",
                            title="Cỡ thùng",
                            scale=alt.Scale(range=["#285943", "#C2412D", "#B4691E", "#5C6B73", "#1B1A17"]),
                        ),
                        tooltip=[
                            alt.Tooltip("ten_anh:N", title="Tên ảnh"),
                            alt.Tooltip("ma_van_don:N", title="Mã vận đơn"),
                            alt.Tooltip("dai_cm:Q", title="Dài (cm)", format=".1f"),
                            alt.Tooltip("rong_cm:Q", title="Rộng (cm)", format=".1f"),
                            alt.Tooltip("carton_size:N", title="Cỡ thùng"),
                        ],
                    )
                    .properties(height=230, background="#FFFEFB")
                    .configure_view(stroke="#DDD6C7", strokeWidth=1)
                    .configure_axis(
                        gridColor="#ECE7DC",
                        domainColor="#DDD6C7",
                        labelColor="#6B665D",
                        titleColor="#1B1A17",
                        labelFont="JetBrains Mono, monospace",
                        titleFont="Be Vietnam Pro, sans-serif",
                        titleFontSize=11,
                    )
                    .configure_legend(
                        labelColor="#1B1A17",
                        titleColor="#6B665D",
                        labelFont="JetBrains Mono, monospace",
                    )
                )
                st.altair_chart(scatter, width="stretch")
            with ch2:
                tier_counts = (
                    ok_filtered["carton_size"]
                    .apply(lambda s: str(s).split(" ")[0] if s else "Khác")
                    .value_counts()
                    .reset_index()
                )
                tier_counts.columns = ["tier", "count"]
                bars = (
                    alt.Chart(tier_counts)
                    .mark_bar(color="#285943", cornerRadiusTopRight=3, cornerRadiusBottomRight=3, height=22)
                    .encode(
                        y=alt.Y("tier:N", title="Nhóm thùng", sort="-x"),
                        x=alt.X("count:Q", title="Số kiện", axis=alt.Axis(tickMinStep=1)),
                        tooltip=[
                            alt.Tooltip("tier:N", title="Nhóm thùng"),
                            alt.Tooltip("count:Q", title="Số kiện"),
                        ],
                    )
                    .properties(height=230, background="#FFFEFB")
                    .configure_view(stroke="#DDD6C7", strokeWidth=1)
                    .configure_axis(
                        gridColor="#ECE7DC",
                        domainColor="#DDD6C7",
                        labelColor="#6B665D",
                        titleColor="#1B1A17",
                        labelFont="JetBrains Mono, monospace",
                        titleFont="Be Vietnam Pro, sans-serif",
                        titleFontSize=11,
                    )
                )
                st.altair_chart(bars, width="stretch")
