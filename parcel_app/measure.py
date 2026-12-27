"""Đo kích thước bưu kiện (dài x rộng, cm) từ ảnh có vật chuẩn.

Vật chuẩn hỗ trợ:
  - Mã ArUco (mặc định DICT_4X4_50, cạnh 5 cm)
  - Tờ giấy A4 (21 x 29.7 cm)

Quy trình:
  1. Tìm vật chuẩn, lấy 4 góc.
  2. (Tuỳ chọn) nắn phối cảnh: homography đưa vật chuẩn về đúng hình vuông/chữ nhật,
     để tỉ lệ px/cm đồng đều trên mặt phẳng đặt hàng.
  3. Tách kiện hàng: YOLOv8-seg (.pt hoặc .onnx) nếu có model, ngược lại dùng xử lý ảnh cổ điển.
  4. cv2.minAreaRect / fit_quad -> khung bao xoay -> dài, rộng (cm).
  5. (Tuỳ chọn) bù chiều cao 3D bằng fit_cuboid (hỗ trợ cả A4 và ArUco đặt dưới bàn,
     tự đọc tiêu cự EXIF FocalLengthIn35mmFilm nếu có).
  6. Đọc mã vạch / QR vận đơn nếu có trên ảnh.
"""
from __future__ import annotations

import gc
import io
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

A4_CM = (21.0, 29.7)
DEFAULT_ARUCO_CM = 5.0
FULL_FRAME_DIAG_MM = math.hypot(36.0, 24.0)  # ~43.2666 mm

ARUCO_DICTS = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
}


@dataclass
class Reference:
    kind: str                 # "aruco" | "a4"
    corners: np.ndarray       # (4,2) float32, thứ tự TL, TR, BR, BL
    size_cm: tuple            # (rộng, cao) thật của vật chuẩn theo thứ tự cạnh corners
    marker_id: int | None = None


@dataclass
class MeasureResult:
    ok: bool
    length_cm: float | None = None
    width_cm: float | None = None
    angle_deg: float | None = None
    px_per_cm: float | None = None
    reference: str | None = None
    method: str | None = None
    rectified: bool = False
    box_points: np.ndarray | None = None          # 4 điểm khung xoay trên ảnh gốc
    annotated: np.ndarray | None = None            # ảnh BGR đã vẽ
    rectified_annotated: np.ndarray | None = None  # ảnh đã nắn góc nhìn thẳng (Top-down) có vẽ khung
    homography_matrix: np.ndarray | None = None    # ma trận H (3x3) từ tọa độ ảnh gốc -> tọa độ ảnh nắn
    scale_factor: float = 1.0                      # tỉ lệ thu nhỏ s áp dụng trước khi đo
    work_px_per_cm: float | None = None            # tỉ lệ px/cm trong không gian ảnh nắn (work)
    ref_points: np.ndarray | None = None           # 4 góc vật chuẩn trên ảnh gốc
    quality_score: int | None = None               # điểm chất lượng ảnh chụp (0..100)
    quality_grade: str | None = None               # "Tốt" | "Khá" | "Cần chụp lại"
    quality_reasons: list[str] = field(default_factory=list)
    waybill_code: str | None = None                # mã vạch / QR vận đơn nếu đọc được
    focal_length_35mm: float | None = None         # tiêu cự quy đổi 35mm từ EXIF (nếu có)
    warnings: list = field(default_factory=list)
    error: str | None = None


# ---------------------------------------------------------------- EXIF & mã vận đơn
def extract_focal_length_35mm(source: bytes | str | Path | None) -> float | None:
    """Đọc EXIF FocalLengthIn35mmFilm (mm) từ bytes hoặc đường dẫn ảnh; trả None nếu không có."""
    if source is None:
        return None
    try:
        from PIL import Image
        if isinstance(source, (bytes, bytearray, memoryview)):
            im = Image.open(io.BytesIO(source))
        else:
            im = Image.open(source)
        with im:
            exif = im.getexif()
            if not exif:
                return None
            val = None
            try:
                sub = exif.get_ifd(0x8769)
                if sub:
                    val = sub.get(41989)
            except Exception:
                val = None
            if val is None:
                val = exif.get(41989)
            if val is None:
                return None
            f35 = float(val)
            if math.isfinite(f35) and 5.0 <= f35 <= 2000.0:
                return f35
    except Exception:
        return None
    return None


def focal_px_from_35mm(shape, focal_length_35mm: float | None = None) -> float:
    """Quy đổi tiêu cự 35mm tương đương (mm) sang tiêu cự theo pixel.
    Nếu không có EXIF, dùng giá trị mặc định 0.6 * hypot(h, w) (~26mm trên cảm biến 35mm)."""
    h, w = shape[:2]
    diag = float(np.hypot(h, w))
    if focal_length_35mm is not None:
        try:
            f35 = float(focal_length_35mm)
            if math.isfinite(f35) and 5.0 <= f35 <= 2000.0:
                return (f35 / FULL_FRAME_DIAG_MM) * diag
        except (TypeError, ValueError):
            pass
    return 0.6 * diag


def _decode_barcode_1d(img_bgr: np.ndarray) -> list[str]:
    found: list[str] = []
    if img_bgr is None or img_bgr.size == 0:
        return found
    try:
        bd = cv2.barcode.BarcodeDetector()
        try:
            bd.setDetectorScales([0.01, 0.03, 0.06, 0.10, 0.16])
        except Exception:
            pass
        candidates = [img_bgr]
        if max(img_bgr.shape[:2]) >= 320:
            candidates.append(cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        for cand in candidates:
            ok, decoded, _types, _ = bd.detectAndDecodeWithType(cand)
            if ok and decoded:
                for s in decoded:
                    s = (s or "").strip()
                    if s and s not in found:
                        found.append(s)
                if found:
                    break
    except Exception:
        pass
    return found


def _decode_qr(img_bgr: np.ndarray) -> list[str]:
    found: list[str] = []
    if img_bgr is None or img_bgr.size == 0:
        return found
    try:
        qd = cv2.QRCodeDetector()
        ok, decoded, _pts, _ = qd.detectAndDecodeMulti(img_bgr)
        if ok and decoded:
            for s in decoded:
                s = (s or "").strip()
                if s and s not in found:
                    found.append(s)
        if not found:
            s, _pts, _ = qd.detectAndDecode(img_bgr)
            s = (s or "").strip()
            if s:
                found.append(s)
    except Exception:
        pass
    return found


def _decode_codes_on_image(img_bgr: np.ndarray, try_qr: bool = True) -> list[str]:
    found = _decode_barcode_1d(img_bgr)
    if not found and try_qr:
        found = _decode_qr(img_bgr)
    if not found:
        try:
            from pyzbar import pyzbar  # type: ignore
            for obj in pyzbar.decode(img_bgr):
                s = obj.data.decode("utf-8", errors="ignore").strip()
                if s and s not in found:
                    found.append(s)
        except Exception:
            pass
    return found


def detect_waybill_code(img_bgr: np.ndarray, box_points: np.ndarray | None = None) -> str | None:
    """Đọc mã vạch 1D hoặc mã QR vận đơn trên ảnh (nếu có)."""
    if img_bgr is None or img_bgr.size == 0:
        return None
    h0, w0 = img_bgr.shape[:2]
    crop_covered_most = False
    # Ưu tiên quét vùng kiện hàng trước nếu đã biết khung hộp (nhanh và sắc nét hơn)
    if box_points is not None:
        pts = np.asarray(box_points, dtype=np.float32).reshape(-1, 2)
        pad = int(0.04 * max(h0, w0))
        x0 = max(0, int(np.floor(pts[:, 0].min())) - pad)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - pad)
        x1 = min(w0, int(np.ceil(pts[:, 0].max())) + pad)
        y1 = min(h0, int(np.ceil(pts[:, 1].max())) + pad)
        if x1 - x0 >= 40 and y1 - y0 >= 40:
            crop = img_bgr[y0:y1, x0:x1]
            crop_covered_most = ((x1 - x0) * (y1 - y0)) >= 0.85 * (h0 * w0)
            sc = min(1.0, 1280 / max(crop.shape[:2]))
            if sc < 1:
                crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            codes = _decode_codes_on_image(crop, try_qr=True)
            if codes:
                return codes[0]
            # Mã vạch 1D dán dọc: chỉ cần chạy BarcodeDetector trên ảnh xoay 90° (rất nhanh)
            codes = _decode_barcode_1d(cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
            if codes:
                return codes[0]
            if crop_covered_most:
                return None

    # Dự phòng quét toàn ảnh nếu mã nằm ở mép/phiếu gửi kế bên hộp
    s = min(1.0, 1280 / max(h0, w0))
    work = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr
    codes = _decode_codes_on_image(work, try_qr=True)
    if codes:
        return codes[0]
    codes = _decode_barcode_1d(cv2.rotate(work, cv2.ROTATE_90_CLOCKWISE))
    return codes[0] if codes else None


# ---------------------------------------------------------------- vật chuẩn
def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def detect_aruco(img: np.ndarray, dict_name="DICT_4X4_50", side_cm=DEFAULT_ARUCO_CM) -> Reference | None:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[dict_name])
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None
    # lấy marker lớn nhất
    areas = [cv2.contourArea(c.reshape(4, 2)) for c in corners]
    i = int(np.argmax(areas))
    c = corners[i].reshape(4, 2).astype(np.float32)   # ArUco đã trả TL,TR,BR,BL
    return Reference("aruco", c, (side_cm, side_cm), int(np.asarray(ids).ravel()[i]))


def detect_a4(img: np.ndarray) -> Reference | None:
    """Tìm tứ giác sáng, tỉ lệ cạnh ~ 1.414."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    cands = []
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.dilate(cv2.Canny(blur, 50, 150), np.ones((3, 3), np.uint8))
    for mask in (th, edges):
        cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 0.01 * h * w or area > 0.9 * h * w:
                continue
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            q = order_corners(approx)
            sides = [np.linalg.norm(q[(k + 1) % 4] - q[k]) for k in range(4)]
            a = (sides[0] + sides[2]) / 2
            b = (sides[1] + sides[3]) / 2
            ratio = max(a, b) / max(min(a, b), 1)
            if not (1.25 < ratio < 1.6):
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(m, q.astype(np.int32), 255)
            mean_v = cv2.mean(gray, m)[0]
            if mean_v < 140:          # giấy phải sáng
                continue
            score = area * (1 - abs(ratio - 1.4142)) * mean_v / 255
            cands.append((score, q, a, b))
    if not cands:
        return _a4_by_levels(img)
    _, q, a, b = max(cands, key=lambda t: t[0])
    # cạnh TL->TR là cạnh "a"
    size = (A4_CM[0], A4_CM[1]) if a < b else (A4_CM[1], A4_CM[0])
    return Reference("a4", q, size)


def _a4_by_levels(img):
    """Dự phòng cho detect_a4 khi giấy bị bóng đổ, góc bị gập hoặc nền có hoa văn sáng.
    Kênh xanh dương làm nổi giấy trắng trên nền vàng/nâu/da tay; quét nhiều ngưỡng rồi khớp 4 cạnh.
    Chỉ nhận khi ít nhất 5 ngưỡng cho cùng một tứ giác."""
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = cv2.GaussianBlur(img[..., 0], (5, 5), 0)
    kernel = np.ones((int(0.02 * max(h, w)) | 1,) * 2, np.uint8)     # xoá nét hoa văn dính vào mép giấy
    found = []
    for level in range(70, 221, 10):
        mask = cv2.morphologyEx((blue > level).astype(np.uint8), cv2.MORPH_OPEN, kernel)
        for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(cnt)
            if not 0.01 * h * w < area < 0.9 * h * w or area < 0.93 * cv2.contourArea(cv2.convexHull(cnt)):
                continue
            q = fit_quad(cnt)
            if q is None:
                continue
            q = order_corners(q)
            if q.min() < 2 or q[:, 0].max() > w - 3 or q[:, 1].max() > h - 3:     # giấy bị cắt ở mép ảnh
                continue
            sides = [np.linalg.norm(q[(k + 1) % 4] - q[k]) for k in range(4)]
            a, b = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
            if not 1.25 < max(a, b) / max(min(a, b), 1) < 1.6:
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(m, q.astype(np.int32), 255)
            if cv2.mean(hsv, m)[1] > 70:      # giấy trắng: ít màu
                continue
            found.append((area, q, a, b))
    tol = 0.02 * max(h, w)
    votes = [sum(np.abs(q - p[1]).max() < tol for p in found) for _, q, _, _ in found]
    if not votes or max(votes) < 5:
        return None
    _, q, a, b = found[int(np.argmax([v + f[0] / (h * w) for v, f in zip(votes, found)]))]
    size = (A4_CM[0], A4_CM[1]) if a < b else (A4_CM[1], A4_CM[0])
    return Reference("a4", q.astype(np.float32), size)


def find_reference(img, mode="auto", aruco_dict="DICT_4X4_50", aruco_cm=DEFAULT_ARUCO_CM):
    if mode in ("auto", "aruco"):
        r = detect_aruco(img, aruco_dict, aruco_cm)
        if r is not None or mode == "aruco":
            return r
    if mode in ("auto", "a4"):
        return detect_a4(img)
    return None


# ---------------------------------------------------------------- phối cảnh
def rectify(img, ref: Reference, max_side=2500):
    """Trả (ảnh nắn, H, px_per_cm) hoặc None nếu nắn ra ảnh quá lớn/méo."""
    h, w = img.shape[:2]
    c = ref.corners
    ref_area_px = cv2.contourArea(c)
    ppc = float(np.sqrt(ref_area_px / (ref.size_cm[0] * ref.size_cm[1])))
    W, H_ = ref.size_cm[0] * ppc, ref.size_cm[1] * ppc
    dst = np.array([[0, 0], [W, 0], [W, H_], [0, H_]], np.float32) + c[0]
    H = cv2.getPerspectiveTransform(c, dst)
    img_corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(img_corners, H).reshape(-1, 2)
    x0, y0 = warped.min(0)
    x1, y1 = warped.max(0)
    ow, oh = x1 - x0, y1 - y0
    if not np.isfinite([ow, oh]).all() or ow > 3 * w or oh > 3 * h:
        return None
    scale = min(1.0, max_side / max(ow, oh))
    T = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale], [0, 0, 1]])
    H2 = T @ H
    out = cv2.warpPerspective(img, H2, (int(ow * scale), int(oh * scale)),
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return out, H2, ppc * scale


# ---------------------------------------------------------------- backend YOLO (.pt & .onnx)
_yolo_cache: dict[str, object] = {}


def _letterbox(img: np.ndarray, size: int = 640):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if canvas.shape[:2] != (size, size):
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR)
    x = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x), (r, left, top, nw, nh)


def _is_low_mem() -> bool:
    return os.environ.get("SCANBOX_LOW_MEM", "").lower() in ("1", "true", "yes")


class _OnnxSegModel:
    """Chạy YOLOv8-seg trực tiếp bằng ONNX Runtime (không cần ultralytics hay auto-update)."""

    def __init__(self, model_path: str):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if _is_low_mem():
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.enable_cpu_mem_arena = False
            so.enable_mem_pattern = False
        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not providers:
            providers = ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(model_path), so, providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.imgsz = inp.shape[2] if len(inp.shape) >= 3 and isinstance(inp.shape[2], int) else 640
        self.dynamic_batch = not isinstance(inp.shape[0], int)

    def _decode_one(self, pred_out: np.ndarray, proto_out: np.ndarray, orig_shape: tuple[int, int],
                    meta: tuple, conf: float, iou_thr: float = 0.7):
        h, w = orig_shape
        r, left, top, nw, nh = meta
        num_masks = proto_out.shape[0]
        mh, mw = proto_out.shape[1], proto_out.shape[2]
        nc = pred_out.shape[0] - 4 - num_masks
        if nc <= 0:
            return [], np.empty(0, np.float32)
        pred = pred_out.T  # (N, 4 + nc + 32)
        scores = pred[:, 4:4 + nc].max(axis=1)
        keep = scores >= conf
        if not np.any(keep):
            return [], np.empty(0, np.float32)
        pred = pred[keep]
        scores = scores[keep]
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        boxes_xywh = np.stack([x1, y1, bw, bh], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, scores.tolist(), float(conf), float(iou_thr))
        if len(idxs) == 0:
            return [], np.empty(0, np.float32)
        idxs = np.asarray(idxs).ravel()[:100]
        coeffs = pred[idxs, 4 + nc:]  # (K, 32)
        raw = coeffs @ proto_out.reshape(num_masks, -1)
        raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
        raw = raw.reshape(-1, mh, mw)

        sx, sy = mw / self.imgsz, mh / self.imgsz
        px0 = max(0, int(round(left * sx)))
        py0 = max(0, int(round(top * sy)))
        px1 = min(mw, max(px0 + 1, int(round((left + nw) * sx))))
        py1 = min(mh, max(py0 + 1, int(round((top + nh) * sy))))

        masks_u8 = []
        confs_out = scores[idxs].astype(np.float32)
        for k, idx in enumerate(idxs):
            sub = raw[k, py0:py1, px0:px1]
            full_prob = cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR)
            bx1 = int(max(0, math.floor((x1[idx] - left) / r)))
            by1 = int(max(0, math.floor((y1[idx] - top) / r)))
            bx2 = int(min(w, math.ceil((x1[idx] + bw[idx] - left) / r)))
            by2 = int(min(h, math.ceil((y1[idx] + bh[idx] - top) / r)))
            m = np.zeros((h, w), np.uint8)
            if bx2 > bx1 and by2 > by1:
                m[by1:by2, bx1:bx2] = (full_prob[by1:by2, bx1:bx2] > 0.5).astype(np.uint8)
            masks_u8.append(m)
        return masks_u8, confs_out

    def predict_batch(self, imgs: list[np.ndarray], conf: float = 0.25):
        if not imgs:
            return []
        xs, metas = [], []
        for im in imgs:
            x, meta = _letterbox(im, self.imgsz)
            xs.append(x)
            metas.append(meta)
        results = []
        if self.dynamic_batch and len(xs) > 1:
            batch = np.stack(xs, axis=0)
            out0, out1 = self.sess.run(None, {self.input_name: batch})
            for i, im in enumerate(imgs):
                results.append(self._decode_one(out0[i], out1[i], im.shape[:2], metas[i], conf))
        else:
            for i, im in enumerate(imgs):
                out0, out1 = self.sess.run(None, {self.input_name: xs[i][None]})
                results.append(self._decode_one(out0[0], out1[0], im.shape[:2], metas[i], conf))
        return results


def release_models() -> None:
    """Giải phóng bộ nhớ session model (hữu ích trong môi trường Cloud RAM thấp)."""
    _yolo_cache.clear()
    gc.collect()


def _load_seg_model(model_path: str):
    key = str(Path(model_path).resolve()) if Path(model_path).exists() else str(model_path)
    if key in _yolo_cache:
        return _yolo_cache[key]
    if str(model_path).lower().endswith(".onnx"):
        model = _OnnxSegModel(str(model_path))
    else:
        from ultralytics import YOLO
        model = YOLO(str(model_path), task="segment")
    _yolo_cache[key] = model
    return model


def _predict_seg_batch(model_path: str, imgs: list[np.ndarray], conf: float = 0.25,
                       imgsz: int = 640, device=None) -> list[tuple[list[np.ndarray], np.ndarray]]:
    """Chạy batch inference trên danh sách ảnh BGR, trả về list[(masks_u8, confs)] đồng nhất cho cả .pt và .onnx."""
    if not imgs:
        return []
    try:
        model = _load_seg_model(model_path)
    except ImportError:
        return [([], np.empty(0, np.float32)) for _ in imgs]

    t0 = time.perf_counter()
    if isinstance(model, _OnnxSegModel):
        out = model.predict_batch(imgs, conf=conf)
        segment_yolo.last_ms = (time.perf_counter() - t0) * 1000.0 / max(len(imgs), 1)
        return out

    kw = dict(verbose=False, conf=conf, imgsz=imgsz, retina_masks=True)
    if device is not None:
        kw["device"] = device
    raw_res = model(imgs, **kw)
    if raw_res and getattr(raw_res[0], "speed", None):
        segment_yolo.last_ms = sum(raw_res[0].speed.values())
    else:
        segment_yolo.last_ms = (time.perf_counter() - t0) * 1000.0 / max(len(imgs), 1)

    out = []
    for im, res in zip(imgs, raw_res):
        if res.masks is None or len(res.masks) == 0:
            out.append(([], np.empty(0, np.float32)))
            continue
        confs = res.boxes.conf.cpu().numpy().astype(np.float32) if res.boxes is not None else np.ones(len(res.masks), np.float32)
        h, w = im.shape[:2]
        masks_u8 = []
        for d in res.masks.data.cpu().numpy():
            m = (d > 0.5).astype(np.uint8)
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            masks_u8.append(m)
        out.append((masks_u8, confs))
    return out


# ---------------------------------------------------------------- tách kiện hàng
def _pick_best_mask_contour(masks_u8: list[np.ndarray], confs: np.ndarray, img_shape: tuple[int, int],
                            ref_poly=None, ref_kind="aruco", min_area_ratio=0.005, max_area_ratio=0.95):
    h, w = img_shape[:2]
    ref_area = cv2.contourArea(ref_poly) if ref_poly is not None else 0.0
    ref_mask = None
    if ref_area > 0 and ref_kind == "a4":
        ref_mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(ref_mask, ref_poly.astype(np.int32), 1)
    best, best_score = None, -1.0
    for m, c in zip(masks_u8, confs):
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        a = cv2.contourArea(cnt)
        if a < min_area_ratio * h * w or a > max_area_ratio * h * w:
            continue
        if ref_mask is not None:
            if (m & ref_mask).sum() > 0.5 * ref_area:
                continue
        elif ref_area and a < 1.5 * ref_area:
            continue
        score = float(c) * a
        if score > best_score:
            best, best_score = cnt.astype(np.float32), score
    return best


def segment_yolo(img, model_path, ref_poly=None, conf=0.25, imgsz=640, device=None, ref_kind="aruco"):
    """Tách kiện hàng bằng YOLOv8-seg (.pt hoặc .onnx). Chọn mask có điểm = conf * diện tích lớn nhất,
    bỏ mask chỉ là vật chuẩn (marker/A4) và mask gần như phủ cả ảnh."""
    preds = _predict_seg_batch(model_path, [img], conf=conf, imgsz=imgsz, device=device)
    if not preds:
        return None
    masks_u8, confs = preds[0]
    if not masks_u8:
        return None
    return _pick_best_mask_contour(masks_u8, confs, img.shape[:2], ref_poly=ref_poly, ref_kind=ref_kind)


segment_yolo.last_ms = None


def segment_yolo_roi(img, rect, model_path, ref_poly=None, conf=0.15, imgsz=640, device=None, ref_kind="aruco"):
    """Chạy YOLOv8-seg (.pt hoặc .onnx) bên trong vùng ROI (x, y, rw, rh) do người dùng khoanh."""
    h, w = img.shape[:2]
    x0, y0, rw, rh = [int(v) for v in rect]
    x, y = max(0, x0), max(0, y0)
    x2, y2 = min(w, x0 + max(0, rw)), min(h, y0 + max(0, rh))
    if x2 - x < 16 or y2 - y < 16:
        return None
    crop = img[y:y2, x:x2]
    local_ref = None
    if ref_poly is not None:
        shifted = ref_poly.astype(np.float32) - np.array([x, y], dtype=np.float32)
        # Chỉ áp dụng lọc vật chuẩn nếu vật chuẩn giao với vùng ROI
        if (shifted[:, 0].max() > 0 and shifted[:, 0].min() < (x2 - x)
                and shifted[:, 1].max() > 0 and shifted[:, 1].min() < (y2 - y)):
            local_ref = shifted
    preds = _predict_seg_batch(model_path, [crop], conf=conf, imgsz=imgsz, device=device)
    if not preds or not preds[0][0]:
        return None
    masks_u8, confs = preds[0]
    cnt = _pick_best_mask_contour(masks_u8, confs, crop.shape[:2],
                                  ref_poly=local_ref, ref_kind=ref_kind,
                                  min_area_ratio=0.01, max_area_ratio=0.995)
    if cnt is None:
        return None
    return cnt + np.array([[[x, y]]], dtype=np.float32)


def fit_quad(cnt):
    """Khớp 4 đường thẳng vào 4 cạnh của contour (bỏ điểm lồi/lõm bất thường), trả 4 góc hoặc None.
    Bền hơn minAreaRect vì một mẩu mask dư không kéo cả khung phình ra."""
    pts = cnt.reshape(-1, 2).astype(np.float32)
    quad = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float32)
    area0 = cv2.contourArea(cnt.astype(np.float32))
    for _ in range(4):
        dist, along = [], []
        for k in range(4):
            a, b = quad[k], quad[(k + 1) % 4]
            d = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            v = pts - a
            dist.append(np.abs(v[:, 0] * d[1] - v[:, 1] * d[0]))
            along.append(v @ d / max(np.linalg.norm(b - a), 1e-6))
        near = np.argmin(dist, axis=0)
        lines = []
        for k in range(4):
            sel = pts[(near == k) & (along[k] > 0.08) & (along[k] < 0.92)]
            if len(sel) < 10:
                return None
            for _ in range(5):          # khớp, bỏ điểm xa, khớp lại
                vx, vy, x, y = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
                r = np.abs((sel[:, 0] - x) * vy - (sel[:, 1] - y) * vx)
                keep = r <= max(2.0, 1.5 * np.median(r))
                if keep.all() or keep.sum() < 10:
                    break
                sel = sel[keep]
            lines.append(np.cross([x, y, 1.0], [x + vx, y + vy, 1.0]))
        q = []
        for k in range(4):              # góc k = giao của cạnh k-1 và cạnh k
            c = np.cross(lines[k - 1], lines[k])
            if abs(c[2]) < 1e-9:
                return None
            q.append(c[:2] / c[2])
        quad = np.array(q, np.float32)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
        return None
    if not 0.8 < cv2.contourArea(quad) / max(area0, 1) < 1.25:
        return None
    return quad


def _consensus_cluster(masks: list[np.ndarray], weights: list[float]):
    """Tìm cụm mask đồng thuận mạnh nhất (IoU > 0.7)."""
    wt = np.array(weights, dtype=np.float32)
    F = np.stack([m[::4, ::4].ravel() for m in masks]).astype(np.float32)
    inter = F @ F.T
    sums = F.sum(1)
    iou = inter / np.maximum(sums[:, None] + sums - inter, 1.0)
    best = int(np.argmax((iou ** 2 * wt).sum(1) * np.sqrt(wt)))
    agree = np.where(iou[best] > 0.7)[0]
    mean_iou = float(iou[best, agree].mean()) if len(agree) else 0.0
    mean_wt = float(wt[agree].mean()) if len(agree) else 0.0
    return wt, agree, mean_iou, mean_wt


def segment_marker_box(img, ref_poly, model_path, conf=0.1, imgsz=640, min_agree=3,
                       ref_kind="aruco", marker_on_box: bool | None = None,
                       early_stop_agree: int = 4):
    """Tìm kiện hàng bằng YOLO (gom batch theo từng tỷ lệ và dừng sớm khi đủ mask đồng thuận chất lượng cao).
    - marker_on_box=True (mặc định với ArUco đặt trên hộp): chỉ giữ mask chứa marker.
    - marker_on_box=False (A4 hoặc ArUco đặt trên bàn): chỉ giữ mask không đè lên vật chuẩn.
    Trả 4 góc hộp (ảnh gốc) hoặc None khi không đủ mask đồng thuận."""
    try:
        _load_seg_model(model_path)
    except ImportError:
        return None

    h, w = img.shape[:2]
    ctr, side = ref_poly.mean(0), float(np.sqrt(cv2.contourArea(ref_poly)))
    marker = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(marker, ref_poly.astype(np.int32), 1)
    marker_px = int(marker.sum())
    if marker_on_box is None:
        marker_on_box = (ref_kind != "a4")
    a4 = (ref_kind == "a4")
    kernel = np.ones((max(3, int((0.08 if a4 else 0.4) * side)) | 1,) * 2, np.uint8)     # khoảng 2 cm

    low_mem = _is_low_mem()
    if a4:
        scales = (None, 3) if low_mem else (None, 2, 3, 4)
    elif not marker_on_box:
        scales = (None, 10) if low_mem else (None, 10, 14)
    else:
        scales = (None, 7) if low_mem else (None, 5, 7, 10, 14)

    masks: list[np.ndarray] = []
    weights: list[float] = []
    early_n = max(min_agree, int(early_stop_agree))

    for size in scales:
        x0, y0, x1, y1 = 0, 0, w, h
        if size:
            half = size * side / 2
            x0, y0 = int(max(0, ctr[0] - half)), int(max(0, ctr[1] - half))
            x1, y1 = int(min(w, ctr[0] + half)), int(min(h, ctr[1] + half))
            if x1 - x0 >= 0.98 * w and y1 - y0 >= 0.98 * h:
                continue
        sub = img[y0:y1, x0:x1]
        crops = [np.rot90(sub, rot).copy() for rot in range(4)]
        batch_preds = _predict_seg_batch(model_path, crops, conf=conf, imgsz=imgsz)

        for rot, (m_list, cf_arr) in enumerate(batch_preds):
            for d, cf in zip(m_list, cf_arr):
                d = np.rot90(d, -rot).astype(np.uint8)
                if d.shape != (y1 - y0, x1 - x0):
                    d = cv2.resize(d, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
                full = np.zeros((h, w), np.uint8)
                full[y0:y1, x0:x1] = d
                area = int(full.sum())
                min_area = (0.03 if a4 else 2.2) * side * side
                if area < min_area or area > 0.9 * h * w:
                    continue
                over = int((full & marker).sum())
                if marker_on_box:
                    if over < 0.8 * marker_px:
                        continue
                else:
                    if over > 0.1 * min(area, marker_px):
                        continue
                cnts, _ = cv2.findContours(cv2.morphologyEx(full, cv2.MORPH_OPEN, kernel),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not cnts:
                    continue
                c = max(cnts, key=cv2.contourArea)
                rw, rh = cv2.minAreaRect(c)[1]
                boxy = cv2.contourArea(c) / max(rw * rh, 1)      # càng vuông vắn càng đáng tin
                full[:] = 0
                cv2.drawContours(full, [c], -1, 1, cv2.FILLED)
                masks.append(full)
                weights.append(float(cf) * boxy ** 4)

        # Dừng sớm nếu đã đủ mask đồng thuận chặt và chất lượng cao
        if len(masks) >= early_n:
            wt, agree, mean_iou, mean_wt = _consensus_cluster(masks, weights)
            if len(agree) >= early_n and mean_iou >= 0.86 and mean_wt >= 0.45:
                break

    if len(masks) < min_agree:
        return None
    wt, agree, _, _ = _consensus_cluster(masks, weights)
    if len(agree) < min_agree:
        return None
    prob = sum(wt[j] * masks[j].astype(np.float32) for j in agree) / wt[agree].sum()
    cnts, _ = cv2.findContours((prob > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    quad = fit_quad(c)
    return quad if quad is not None else cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)


def _nelder_mead(f, x, step, iters=400):
    """Tìm cực tiểu không cần đạo hàm (tránh phải cài thêm scipy)."""
    for _ in range(2):                      # chạy lại một lần để thoát điểm kẹt
        X = [x] + [x + d for d in np.diag(step)]
        F = [f(p) for p in X]
        for _ in range(iters):
            o = np.argsort(F)
            X, F = [X[k] for k in o], [F[k] for k in o]
            if F[-1] - F[0] < 1e-7:
                break
            c = np.mean(X[:-1], axis=0)
            r = 2 * c - X[-1]
            fr = f(r)
            if fr < F[0]:
                e = 3 * c - 2 * X[-1]
                fe = f(e)
                X[-1], F[-1] = (e, fe) if fe < fr else (r, fr)
            elif fr < F[-2]:
                X[-1], F[-1] = r, fr
            else:
                k = (c + (r if fr < F[-1] else X[-1])) / 2
                fk = f(k)
                if fk < min(fr, F[-1]):
                    X[-1], F[-1] = k, fk
                else:
                    X = [X[0]] + [(p + X[0]) / 2 for p in X[1:]]
                    F = [F[0]] + [f(p) for p in X[1:]]
        x = X[int(np.argmin(F))]
    return x, min(F)


def fit_cuboid(quad, ref: Reference, shape, height_cm, focal_length_35mm: float | None = None):
    """Vật chuẩn nằm trên bàn còn mặt hộp cao hơn height_cm: dựng hộp 3D đứng trên bàn sao cho hình chiếu
    khớp vùng hộp trong ảnh. Nhờ vậy bỏ được mặt bên và bù được phần phóng to do hộp cao.
    Dùng được cho cả giấy A4 và ArUco đặt dưới bàn; ưu tiên tiêu cự EXIF FocalLengthIn35mmFilm nếu có.
    Trả (dài, rộng, 4 góc mặt trên trong ảnh, cạnh 0-1 là cạnh dài) hoặc None."""
    h, w = shape[:2]
    f = focal_px_from_35mm(shape, focal_length_35mm)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    rw, rh = ref.size_cm
    obj = np.array([[0, 0, 0], [rw, 0, 0], [rw, rh, 0], [0, rh, 0]], np.float32)
    ok, rvec, tvec = cv2.solvePnP(obj, ref.corners.astype(np.float32), K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    up = float(np.sign((-cv2.Rodrigues(rvec)[0].T @ tvec)[2, 0]))      # phía có camera là phía trên
    if up == 0.0:
        up = 1.0
    Hinv = cv2.getPerspectiveTransform(ref.corners.astype(np.float32), obj[:, :2].copy())
    ground = cv2.perspectiveTransform(quad.reshape(-1, 1, 2).astype(np.float32), Hinv)
    (cx, cy), (a, b), ang = cv2.minAreaRect(ground)
    target = cv2.convexHull(quad.astype(np.float32))
    area_t = cv2.contourArea(target)

    def corners(p):                          # 4 góc đáy rồi 4 góc mặt trên, chiếu lên ảnh
        c, s = np.cos(p[2]), np.sin(p[2])
        base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [p[3] / 2, p[4] / 2] @ np.array([[c, s], [-s, c]]) + p[:2]
        pts = np.vstack([np.c_[base, np.zeros(4)], np.c_[base, np.full(4, up * height_cm)]])
        return cv2.projectPoints(pts, rvec, tvec, K, None)[0].reshape(-1, 2).astype(np.float32)

    def cost(p):
        if min(p[3], p[4]) < 0.5:
            return 2.0
        hull = cv2.convexHull(corners(p))
        inter = cv2.intersectConvexConvex(hull, target)[0]
        return 1 - inter / max(cv2.contourArea(hull) + area_t - inter, 1e-6)

    p, err = _nelder_mead(cost, np.array([cx, cy, np.deg2rad(ang), 0.9 * a, 0.9 * b]),
                          np.array([1, 1, 0.1, 0.1 * a, 0.1 * b]))
    if err > 0.15:
        return None
    top = corners(p)[4:]
    if p[3] < p[4]:
        top = np.roll(top, -1, axis=0)
    return float(max(p[3], p[4])), float(min(p[3], p[4])), top


def _erase_reference(img, ref_poly, grow=1.0):
    """Tô vùng vật chuẩn bằng màu nền xung quanh để nó không bị nhận nhầm là kiện hàng.
    grow > 1 phóng to đa giác quanh tâm (để xoá cả viền trắng của marker)."""
    h, w = img.shape[:2]
    ctr = ref_poly.mean(0)
    poly = (ref_poly - ctr) * grow + ctr
    inner = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(inner, poly.astype(np.int32), 255)
    k = max(5, int(np.sqrt(cv2.contourArea(ref_poly)) * 0.15)) | 1
    inner = cv2.dilate(inner, np.ones((k, k), np.uint8))
    ring = cv2.dilate(inner, np.ones((k, k), np.uint8)) & ~inner
    color = np.median(img[ring > 0], axis=0) if ring.any() else np.array([128, 128, 128])
    out = img.copy()
    out[inner > 0] = color
    return out, inner


def segment_grabcut(img, rect, ref_poly=None, iters=5):
    """Tách vật trong khung ROI do người dùng chọn (x, y, w, h) bằng GrabCut."""
    h, w = img.shape[:2]
    x0, y0, rw0, rh0 = [int(v) for v in rect]
    x, y = max(0, x0), max(0, y0)
    x2, y2 = min(w - 1, x0 + max(0, rw0)), min(h - 1, y0 + max(0, rh0))
    rw, rh = x2 - x, y2 - y
    if rw < 10 or rh < 10:
        return None
    # chạy trên ảnh thu nhỏ cho nhanh
    sc = min(1.0, 800 / max(h, w))
    small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else img
    mask = np.zeros(small.shape[:2], np.uint8)
    r = (int(x * sc), int(y * sc), max(2, int(rw * sc)), max(2, int(rh * sc)))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, r, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if ref_poly is not None:
        cv2.fillConvexPoly(fg, (ref_poly * sc).astype(np.int32), 0)
    k = max(3, int(min(small.shape[:2]) * 0.01)) | 1
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    return (c.astype(np.float32) / sc)


def segment_classic(img, ref_poly=None, valid_mask=None, ref_grow=1.0):
    h, w = img.shape[:2]
    work = img
    if ref_poly is not None:
        work, _ = _erase_reference(img, ref_poly, ref_grow)
    lab = cv2.cvtColor(cv2.GaussianBlur(work, (7, 7), 0), cv2.COLOR_BGR2LAB)
    k = max(3, int(min(h, w) * 0.01)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))

    masks = []
    # 1) cạnh trên cả 3 kênh Lab
    edges = np.zeros((h, w), np.uint8)
    for ch in cv2.split(lab):
        v = np.median(ch)
        edges |= cv2.Canny(ch, int(max(0, 0.66 * v)), int(min(255, 1.33 * v)) + 1)
    e = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, cnts, -1, 255, cv2.FILLED)
    masks.append(("edges", filled))
    # 2) khác biệt màu so với nền (ước lượng từ viền ảnh)
    if valid_mask is not None:   # ảnh đã nắn: lấy mẫu nền ở mép vùng hợp lệ
        ring = valid_mask & ~cv2.erode(valid_mask, np.ones((15, 15), np.uint8))
        border = lab[ring > 0]
    if valid_mask is None or len(border) < 50:
        border = np.concatenate([lab[:5].reshape(-1, 3), lab[-5:].reshape(-1, 3),
                                 lab[:, :5].reshape(-1, 3), lab[:, -5:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab.astype(np.float32) - bg, axis=2)
    if valid_mask is not None:
        dist[valid_mask == 0] = 0
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, th = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
    masks.append(("color", th))

    # 3) độ "mịn": mặt hộp carton đồng màu, ít vân -> độ lệch chuẩn cục bộ thấp,
    #    còn sàn đá/gỗ có vân. Dùng được cả khi hộp và nền cùng tông màu.
    gray = cv2.GaussianBlur(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
    win = max(7, int(min(h, w) * 0.03)) | 1
    mu = cv2.blur(gray, (win, win))
    sd = np.sqrt(np.maximum(cv2.blur(gray * gray, (win, win)) - mu * mu, 0))
    if valid_mask is not None:
        sd_ref = float(np.median(sd[valid_mask > 0])) if (valid_mask > 0).any() else float(np.median(sd))
    else:
        sd_ref = float(np.median(sd))
    smooth = (sd < max(1.0, 0.5 * sd_ref)).astype(np.uint8) * 255
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, kernel)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, kernel, iterations=3)
    masks.append(("smooth", smooth))

    # vùng "ngoài ảnh": mép ảnh + phần đen do nắn phối cảnh
    outside = np.zeros((h, w), np.uint8)
    outside[:3], outside[-3:], outside[:, :3], outside[:, -3:] = 255, 255, 255, 255
    if valid_mask is not None:
        outside |= ~valid_mask
    outside = cv2.dilate(outside, np.ones((7, 7), np.uint8))

    area_valid = float((valid_mask > 0).sum()) if valid_mask is not None else float(h * w)
    ref_area = cv2.contourArea(ref_poly) if ref_poly is not None else 0
    best = None
    debug = []
    for name, m in masks:
        if valid_mask is not None:
            m = m & valid_mask
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            a = cv2.contourArea(c)
            if a < 0.01 * h * w or a > 0.6 * area_valid:   # chiếm quá nửa ảnh -> gần như chắc là nền
                continue
            if ref_area and a < 2.5 * ref_area:
                ctr = ref_poly.mean(0)
                if cv2.pointPolygonTest(c, (float(ctr[0]), float(ctr[1])), False) >= 0:
                    continue
            # độ "đặc": diện tích contour / diện tích khung xoay -> hộp thường gần 1
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            solidity = a / max(rw * rh, 1)
            # độ mịn bên trong so với toàn ảnh: hộp thật thường mịn hơn nền
            cm = np.zeros((h, w), np.uint8)
            cv2.drawContours(cm, [c], -1, 255, cv2.FILLED)
            inner_sd = float(np.median(sd[cm > 0]))
            smooth_gain = min(4.0, (sd_ref + 0.5) / (inner_sd + 0.5))
            score = a * solidity ** 2 * smooth_gain ** 2
            pts = c.reshape(-1, 2)
            touch = float(np.mean(outside[pts[:, 1].clip(0, h - 1), pts[:, 0].clip(0, w - 1)] > 0))
            if touch > 0.15:          # kiện hàng thường không bị cắt bởi mép ảnh
                score *= 0.1
            debug.append((name, int(a), round(solidity, 2), round(inner_sd, 2), round(sd_ref, 2), round(touch, 2), int(score)))
            if best is None or score > best[0]:
                best = (score, c, name)
    segment_classic.debug = sorted(debug, key=lambda d: -d[-1])[:6]
    if best is None:
        return None, None
    cnt = best[1]
    refined = refine_grabcut(img, cnt, band=max(win, k * 2), ref_poly=ref_poly, ref_grow=ref_grow)
    if refined is not None:
        a0, a1 = cv2.contourArea(cnt), cv2.contourArea(refined)
        if 0.75 < a1 / max(a0, 1) < 1.35:
            return refined.astype(np.float32), best[2] + "+GrabCut"
    return cnt.astype(np.float32), best[2]


def refine_grabcut(img, cnt, band=15, ref_poly=None, ref_grow=1.0, iters=4):
    """Làm sắc biên vùng đã chọn: lõi = chắc chắn là hộp, dải quanh biên = chưa chắc, ngoài = nền."""
    h, w = img.shape[:2]
    sc = min(1.0, 900 / max(h, w))
    small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) if sc < 1 else img
    region = np.zeros(small.shape[:2], np.uint8)
    cv2.drawContours(region, [(cnt * sc).astype(np.int32)], -1, 255, cv2.FILLED)
    b = max(3, int(band * sc)) | 1
    core = cv2.erode(region, np.ones((b, b), np.uint8))
    outer = cv2.dilate(region, np.ones((2 * b + 1, 2 * b + 1), np.uint8))
    if not core.any():
        return None
    mask = np.full(region.shape, cv2.GC_BGD, np.uint8)
    mask[outer > 0] = cv2.GC_PR_BGD
    mask[region > 0] = cv2.GC_PR_FGD
    mask[core > 0] = cv2.GC_FGD
    if ref_poly is not None:   # vật chuẩn trên nắp hộp: coi là thuộc hộp
        ctr = ref_poly.mean(0)
        poly = ((ref_poly - ctr) * ref_grow + ctr) * sc
        inside = np.zeros_like(region)
        cv2.fillConvexPoly(inside, poly.astype(np.int32), 255)
        if (inside & core).any():
            mask[inside > 0] = cv2.GC_FGD
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, mask, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea).astype(np.float32) / sc


# ---------------------------------------------------------------- vẽ nhãn an toàn trong khung ảnh
def _clamp_text_origin(mid_pt, text: str, font: int, font_scale: float, thickness: int,
                       img_shape: tuple[int, int], margin: int | None = None,
                       occupied: list[tuple[int, int, int, int]] | None = None) -> tuple[int, int]:
    """Tính tọa độ (x, y) đặt chữ của cv2.putText sao cho toàn bộ khung chữ nằm gọn trong ảnh."""
    h, w = img_shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = max(6, thickness * 2) if margin is None else int(margin)
    mx, my = float(mid_pt[0]), float(mid_pt[1])
    x = int(round(mx - tw / 2.0))
    y = int(round(my + th / 2.0))

    min_x = pad
    max_x = w - tw - pad
    if max_x < min_x:
        x = max(0, (w - tw) // 2)
    else:
        x = max(min_x, min(max_x, x))

    min_y = th + pad
    max_y = h - baseline - pad
    if max_y < min_y:
        y = max(th, min(h - baseline, (h + th) // 2))
    else:
        y = max(min_y, min(max_y, y))

    if occupied is not None:
        box = (x, y - th, x + tw, y + baseline)
        for ox0, oy0, ox1, oy1 in occupied:
            if not (box[2] < ox0 or box[0] > ox1 or box[3] < oy0 or box[1] > oy1):
                shift = th + baseline + pad
                cand_y = y + shift if (y + shift <= max_y) else (y - shift)
                y = max(min_y, min(max_y, cand_y)) if max_y >= min_y else y
                break
        occupied.append((x, y - th, x + tw, y + baseline))
    return int(x), int(y)


def _draw_measurement_overlay(img_bgr: np.ndarray, box_pts: np.ndarray, ref_pts: np.ndarray | None,
                              L: float, W: float, long_edge_01: bool = True) -> np.ndarray:
    """Vẽ khung vật chuẩn, khung bao kiện hàng và nhãn kích thước lên bản sao ảnh BGR."""
    out = img_bgr.copy()
    h0, w0 = out.shape[:2]
    t = max(2, int(max(h0, w0) / 400))
    if ref_pts is not None:
        cv2.polylines(out, [ref_pts.astype(np.int32)], True, (45, 130, 195), t, cv2.LINE_AA)
    cv2.polylines(out, [box_pts.astype(np.int32)], True, (67, 135, 85), t, cv2.LINE_AA)
    for p in box_pts:
        cv2.circle(out, tuple(p.astype(int)), max(4, t * 2), (45, 65, 194), -1, cv2.LINE_AA)
        cv2.circle(out, tuple(p.astype(int)), max(4, t * 2), (255, 255, 255), max(1, t // 2), cv2.LINE_AA)

    def mid(a, b):
        return (a + b) / 2.0

    e01 = np.linalg.norm(box_pts[1] - box_pts[0])
    e12 = np.linalg.norm(box_pts[2] - box_pts[1])
    use_01 = long_edge_01 or e01 >= e12
    long_edge = (box_pts[0], box_pts[1]) if use_01 else (box_pts[1], box_pts[2])
    short_edge = (box_pts[1], box_pts[2]) if use_01 else (box_pts[0], box_pts[1])
    fs = max(0.6, max(h0, w0) / 1200)
    occupied: list[tuple[int, int, int, int]] = []
    for (a, b), txt in ((long_edge, f"D {L:.1f} cm"), (short_edge, f"R {W:.1f} cm")):
        p = _clamp_text_origin(mid(a, b), txt, cv2.FONT_HERSHEY_SIMPLEX, fs, t + 3,
                               (h0, w0), occupied=occupied)
        cv2.putText(out, txt, p, cv2.FONT_HERSHEY_SIMPLEX, fs, (23, 26, 27), t + 3, cv2.LINE_AA)
        cv2.putText(out, txt, p, cv2.FONT_HERSHEY_SIMPLEX, fs, (236, 243, 246), t, cv2.LINE_AA)
    return out


def assess_capture_quality(
    ref_corners: np.ndarray,
    ppc_orig: float,
    rectified: bool,
    warnings: list[str] | None = None,
) -> tuple[int, str, list[str]]:
    """Đánh giá chất lượng góc chụp dựa trên độ méo phối cảnh vật chuẩn, mật độ px/cm và cảnh báo.
    Trả (score 0..100, grade 'Tốt'|'Khá'|'Cần chụp lại', reasons)."""
    pts = np.asarray(ref_corners, dtype=np.float64).reshape(4, 2)
    edges = [float(np.linalg.norm(pts[(k + 1) % 4] - pts[k])) for k in range(4)]
    min_e02 = max(min(edges[0], edges[2]), 1e-6)
    min_e13 = max(min(edges[1], edges[3]), 1e-6)
    skew_ratio = max(max(edges[0], edges[2]) / min_e02, max(edges[1], edges[3]) / min_e13)

    # Độ lệch góc vuông lớn nhất tại 4 góc vật chuẩn
    max_angle_dev = 0.0
    for k in range(4):
        v1 = pts[(k - 1) % 4] - pts[k]
        v2 = pts[(k + 1) % 4] - pts[k]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom > 1e-6:
            cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
            ang = math.degrees(math.acos(cos_a))
            max_angle_dev = max(max_angle_dev, abs(90.0 - ang))

    score = 100.0
    reasons: list[str] = []

    # 1) Mức độ nghiêng / méo phối cảnh
    if skew_ratio > 1.25 or max_angle_dev > 16.0:
        score -= 32.0
        reasons.append(f"Góc chụp nghiêng mạnh (lệch góc {max_angle_dev:.0f}°)")
    elif skew_ratio > 1.12 or max_angle_dev > 8.0:
        score -= 14.0
        reasons.append(f"Góc chụp hơi nghiêng (lệch góc {max_angle_dev:.0f}°)")
    else:
        reasons.append("Góc chụp thẳng tốt từ trên xuống")

    # 2) Mật độ điểm ảnh px/cm
    if not math.isfinite(ppc_orig) or ppc_orig < 8.0:
        score -= 30.0
        reasons.append(f"Độ phân giải thấp ({ppc_orig:.1f} px/cm)")
    elif ppc_orig < 15.0:
        score -= 12.0
        reasons.append(f"Mật độ điểm ảnh trung bình ({ppc_orig:.1f} px/cm)")
    else:
        reasons.append(f"Độ nét tốt ({ppc_orig:.1f} px/cm)")

    # 3) Nắn phối cảnh & cảnh báo
    if not rectified:
        score -= 18.0
        reasons.append("Chưa nắn phối cảnh")

    warn_list = list(warnings or [])
    if warn_list:
        severe = any(("kém tin cậy" in w.lower() or "quá nghiêng" in w.lower() or "không bù được" in w.lower()) for w in warn_list)
        score -= 22.0 if severe else 10.0
        reasons.append(f"{len(warn_list)} cảnh báo đo")

    final_score = int(round(max(0.0, min(100.0, score))))
    if final_score >= 78:
        grade = "Tốt"
    elif final_score >= 52:
        grade = "Khá"
    else:
        grade = "Cần chụp lại"
    return final_score, grade, reasons


def _order_quad_cyclic(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm theo thứ tự vòng quanh tâm để tránh cạnh tự cắt nhau khi người dùng kéo tay."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    ctr = p.mean(axis=0)
    angles = np.arctan2(p[:, 1] - ctr[1], p[:, 0] - ctr[0])
    order = np.argsort(angles)
    return p[order].astype(np.float32)


def measure_from_quad(
    quad_orig: np.ndarray | list,
    homography_matrix: np.ndarray | None = None,
    px_per_cm: float | None = None,
    work_px_per_cm: float | None = None,
    scale_factor: float = 1.0,
) -> tuple[float, float, float]:
    """Tính lại (dài_cm, rộng_cm, góc_nghiêng_độ) tức thì từ 4 đỉnh hộp do người dùng kéo chỉnh tay
    trên ảnh gốc, sử dụng ma trận homography H (nếu có) mà không cần chạy lại AI."""
    pts = np.asarray(quad_orig, dtype=np.float32)
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        raise ValueError("Cần đúng 4 đỉnh tọa độ hợp lệ (shape 4x2).")
    ordered = _order_quad_cyclic(pts)

    if homography_matrix is not None:
        H = np.asarray(homography_matrix, dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all():
            raise ValueError("Ma trận homography không hợp lệ.")
        projected = cv2.perspectiveTransform(ordered.reshape(-1, 1, 2), H).reshape(4, 2)
        denom = float(work_px_per_cm) if (work_px_per_cm and work_px_per_cm > 0) else (
            float(px_per_cm) * float(scale_factor) if (px_per_cm and px_per_cm > 0) else 0.0
        )
    else:
        projected = ordered
        denom = float(px_per_cm) if (px_per_cm and px_per_cm > 0) else 0.0

    if not math.isfinite(denom) or denom <= 0:
        raise ValueError("Thiếu tỉ lệ px_per_cm hợp lệ để quy đổi kích thước.")

    edges = [float(np.linalg.norm(projected[(k + 1) % 4] - projected[k])) for k in range(4)]
    a = (edges[0] + edges[2]) / 2.0
    b = (edges[1] + edges[3]) / 2.0
    length_cm = max(a, b) / denom
    width_cm = min(a, b) / denom

    v = (projected[1] - projected[0]) if a >= b else (projected[2] - projected[1])
    angle_deg = math.degrees(math.atan2(float(v[1]), float(v[0])))
    if angle_deg > 90.0:
        angle_deg -= 180.0
    elif angle_deg < -90.0:
        angle_deg += 180.0
    return round(length_cm, 2), round(width_cm, 2), round(angle_deg, 1)


# ---------------------------------------------------------------- hàm chính
def measure(img_bgr: np.ndarray, ref_mode="auto", aruco_dict="DICT_4X4_50",
            aruco_cm=DEFAULT_ARUCO_CM, use_rectify=True, yolo_model: str | None = None,
            roi: tuple | None = None, box_height_cm: float | None = None,
            focal_length_35mm: float | None = None, read_barcode: bool = True) -> MeasureResult:
    """roi: (x0, y0, x1, y1) theo tỉ lệ 0..1 của ảnh gốc, vùng chứa kiện hàng (tuỳ chọn).
    Khi có roi và có yolo_model, chạy YOLO trong vùng ROI trước rồi mới dự phòng GrabCut.
    box_height_cm: chiều cao hộp, dùng để bù sai số khi vật chuẩn (A4 hoặc ArUco) nằm trên bàn.
    focal_length_35mm: tiêu cự quy đổi 35mm từ EXIF (mm) để bù chiều cao chính xác hơn."""
    r = MeasureResult(ok=False, focal_length_35mm=focal_length_35mm)
    if img_bgr is None:
        r.error = "Không đọc được ảnh."
        return r
    # giới hạn kích thước để chạy nhanh (và tiết kiệm RAM trong chế độ Cloud low-mem)
    low_mem = _is_low_mem()
    max_in = 1024 if low_mem else 1600
    h0, w0 = img_bgr.shape[:2]
    s = min(1.0, max_in / max(h0, w0))
    img = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img_bgr.copy()

    ref = find_reference(img, ref_mode, aruco_dict, aruco_cm)
    if ref is None:
        r.error = "Không tìm thấy vật chuẩn (ArUco hoặc giấy A4)."
        r.annotated = img
        return r
    r.reference = "ArUco" + (f" id={ref.marker_id}" if ref.marker_id is not None else "") if ref.kind == "aruco" else "Giấy A4"

    work, H, ppc = img, None, None
    if use_rectify:
        rr = rectify(img, ref, max_side=1280 if low_mem else 2500)
        if rr is not None:
            work, H, ppc = rr
            r.rectified = True
        else:
            r.warnings.append("Không nắn được phối cảnh (góc chụp quá nghiêng), dùng tỉ lệ đơn giản.")
    if H is None:
        c = ref.corners
        sides = [np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]
        ppc = float((sides[0] + sides[2]) / 2 / ref.size_cm[0] + (sides[1] + sides[3]) / 2 / ref.size_cm[1]) / 2

    ref_poly = ref.corners if H is None else cv2.perspectiveTransform(ref.corners.reshape(-1, 1, 2), H).reshape(4, 2)
    valid = None
    if H is not None:   # bỏ vùng đen do warp
        valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), H, (work.shape[1], work.shape[0]))
        valid[:1], valid[-1:], valid[:, :1], valid[:, -1:] = 0, 0, 0, 0
        valid = cv2.erode(valid, np.ones((9, 9), np.uint8))

    has_yolo = bool(yolo_model and Path(yolo_model).exists())
    ref_on_table = (ref.kind == "a4") or bool(box_height_cm and box_height_cm > 0)

    cnt, method, quad = None, None, None
    if roi is None and has_yolo:
        quad = segment_marker_box(img, ref.corners, yolo_model, ref_kind=ref.kind,
                                  marker_on_box=(not ref_on_table))
        if quad is not None:
            if ref.kind == "a4":
                method = "YOLOv8-seg + giấy A4"
            elif ref_on_table:
                method = "YOLOv8-seg + marker (trên bàn)"
            else:
                method = "YOLOv8-seg + marker"
            cnt = quad.reshape(-1, 1, 2)
            if H is not None:
                cnt = cv2.perspectiveTransform(cnt, H)
        elif ref.kind == "a4":
            r.warnings.append("Không đủ mask hộp bên cạnh giấy A4, kết quả kém tin cậy: hãy đặt hộp và giấy cạnh nhau, không chồng lên nhau.")
        elif ref_on_table:
            r.warnings.append("Không đủ mask hộp bên cạnh marker trên bàn, chuyển sang phương án dự phòng.")
        else:
            r.warnings.append("Không đủ mask chứa marker, kết quả kém tin cậy: hãy đặt marker lên mặt hộp.")

    if roi is not None:
        x0, y0, x1, y1 = roi
        ih, iw = img.shape[:2]
        pts = np.array([[x0 * iw, y0 * ih], [x1 * iw, y0 * ih], [x1 * iw, y1 * ih], [x0 * iw, y1 * ih]], np.float32)
        if H is not None:
            pts = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(4, 2)
        bx, by, bw, bh = cv2.boundingRect(pts.astype(np.float32))
        if has_yolo:
            cnt = segment_yolo_roi(work, (bx, by, bw, bh), yolo_model, ref_poly=ref_poly, ref_kind=ref.kind)
            method = "YOLOv8-seg trong vùng chọn" if cnt is not None else None
            if cnt is None:
                r.warnings.append("YOLO không tìm thấy kiện hàng trong vùng chọn, chuyển sang GrabCut.")
        if cnt is None:
            cnt = segment_grabcut(work, (bx, by, bw, bh), ref_poly)
            method = "GrabCut trong vùng chọn" if cnt is not None else None
            if cnt is None:
                r.warnings.append("GrabCut không tách được trong vùng chọn, thử cách khác.")

    if cnt is None and has_yolo:
        cnt = segment_yolo(work, yolo_model, ref_poly, ref_kind=ref.kind)
        method = "YOLOv8-seg" if cnt is not None else None
        if cnt is None:
            r.warnings.append("YOLO không tìm thấy kiện hàng, chuyển sang xử lý ảnh cổ điển.")
    if cnt is None:
        cnt, m = segment_classic(work, ref_poly, valid, 1.4 if ref.kind == "aruco" else 1.05)
        method = f"Cổ điển ({m})" if cnt is not None else None
    if cnt is None:
        r.error = "Không tách được kiện hàng khỏi nền."
        r.annotated = img
        if low_mem:
            release_models()
        return r
    r.method = method

    rect = cv2.minAreaRect(cnt)
    (cx, cy), (rw, rh), ang = rect
    L, W = max(rw, rh) / ppc, min(rw, rh) / ppc
    box = cv2.boxPoints(rect).astype(np.float32)
    if quad is not None:        # 4 góc thật của mặt hộp: lấy trung bình hai cạnh đối diện
        q = cnt.reshape(4, 2)
        e = [float(np.linalg.norm(q[(k + 1) % 4] - q[k])) for k in range(4)]
        a, b = (e[0] + e[2]) / 2, (e[1] + e[3]) / 2
        L, W = max(a, b) / ppc, min(a, b) / ppc
        box = quad if a >= b else np.roll(quad, -1, axis=0)     # cạnh 0-1 là cạnh dài
    elif H is not None:
        box = cv2.perspectiveTransform(box.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(4, 2)

    # Bù chiều cao 3D khi vật chuẩn nằm dưới bàn (hỗ trợ cả A4 và ArUco)
    if box_height_cm and box_height_cm > 0:
        quad_for_fit = quad if quad is not None else box
        fit = fit_cuboid(quad_for_fit, ref, img.shape, float(box_height_cm),
                         focal_length_35mm=focal_length_35mm)
        if fit is not None:
            L, W, box = fit
            r.method += " + bù chiều cao"
            if focal_length_35mm is not None:
                r.method += f" (EXIF {focal_length_35mm:g}mm)"
            quad = box  # cạnh 0-1 đã là cạnh dài
        else:
            r.warnings.append("Không bù được chiều cao hộp, số đo có thể lớn hơn thật.")
    elif ref.kind == "a4":
        r.warnings.append("Mặt hộp cao hơn tờ giấy nên số đo thường lớn hơn thật. Nhập chiều cao hộp để bù.")

    if ref_mode != "a4" and ref.kind == "aruco" and L < 1.5 * aruco_cm:
        r.warnings.append("Kiện hàng rất nhỏ so với marker, sai số tương đối sẽ lớn.")

    # đổi về toạ độ ảnh gốc
    box_orig = box / s
    ref_orig = ref.corners / s

    if read_barcode:
        r.waybill_code = detect_waybill_code(img_bgr, box_orig)

    out = _draw_measurement_overlay(img_bgr, box_orig, ref_orig, L, W, long_edge_01=(quad is not None))

    H_orig = None
    rect_ann = None
    if H is not None:
        H_orig = (H @ np.diag([float(s), float(s), 1.0])).astype(np.float64)
        box_rect = cv2.perspectiveTransform(box_orig.reshape(-1, 1, 2).astype(np.float32), H_orig).reshape(4, 2)
        rect_ann = _draw_measurement_overlay(work, box_rect, ref_poly, L, W, long_edge_01=(quad is not None))

    ppc_orig = float(ppc / s)
    q_score, q_grade, q_reasons = assess_capture_quality(ref_orig, ppc_orig, r.rectified, r.warnings)

    r.ok = True
    r.length_cm, r.width_cm = round(L, 2), round(W, 2)
    r.angle_deg = round(float(ang), 1)
    # quy về px/cm trên ảnh gốc (khi đã nắn, đây là tỉ lệ trên ảnh nắn tương đương)
    r.px_per_cm = round(ppc_orig, 3)
    r.box_points = box_orig
    r.ref_points = ref_orig
    r.annotated = out
    r.rectified_annotated = rect_ann
    r.homography_matrix = H_orig
    r.scale_factor = float(s)
    r.work_px_per_cm = float(ppc)
    r.quality_score = q_score
    r.quality_grade = q_grade
    r.quality_reasons = q_reasons
    if low_mem:
        release_models()
    return r


def imread_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
