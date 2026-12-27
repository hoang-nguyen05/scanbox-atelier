"""Máy chủ nhỏ cho app điện thoại (ScanBox Pocket PWA):
nhận ảnh, đo bằng parcel_app/measure.py, lưu thumbnail & cỡ thùng carton,
đồng bộ lịch sử đo trực tiếp với Streamlit qua parcel_app/storage.py (SQLite),
hỗ trợ in nhãn nhiệt A6, sửa mã vận đơn, xuất Excel và bảo vệ bằng mã PIN trên mạng LAN.

Chạy:  chay_app_dien_thoai.bat   (rồi quét mã QR bằng điện thoại cùng Wi-Fi)
Tuỳ chọn:
  python server.py [--pin 1234 | --no-pin] [--model ../parcel_app/models/best.onnx] [--port 8600] [--no-browser]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import html
import importlib.util
import json
import math
import os
import secrets
import socket
import sys
import threading
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
APP = HERE.parent / "parcel_app"
sys.path.insert(0, str(APP))
import cartons as C  # noqa: E402
import labels as LBL  # noqa: E402
import measure as M  # noqa: E402
import storage as S  # noqa: E402

def _default_model_path() -> str:
    has_ultralytics = importlib.util.find_spec("ultralytics") is not None
    prefer_onnx = os.environ.get("SCANBOX_PREFER_ONNX", "").lower() in ("1", "true", "yes") or not has_ultralytics
    onnx = APP / "models" / "best.onnx"
    pt = APP / "models" / "best.pt"
    if prefer_onnx and onnx.exists():
        return str(onnx)
    if has_ultralytics and pt.exists():
        return str(pt)
    return str(onnx if onnx.exists() else pt)


DEFAULT_MODEL = _default_model_path()
VALID_REF_MODES = {"auto", "aruco", "a4"}
PORT = 8600
MAX_BYTES = 30 * 1024 * 1024
LOCK = threading.Lock()          # model chỉ xử lý một ảnh mỗi lúc


def lan_ip() -> str:
    """IP của card mạng đang ra Internet (không gửi gói tin nào)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 80))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def number(query: dict, key: str, default: float, low: float, high: float) -> float:
    v = float(query.get(key, [default])[0])
    if not math.isfinite(v) or not low <= v <= high:
        raise ValueError(key)
    return v


def build_excel_from_db(db_path: Path | str | None = None) -> bytes:
    import pandas as pd
    from report import build_excel

    records = S.load_records(db_path)
    if not records:
        df = pd.DataFrame(columns=[
            "stt", "ma_van_don", "ten_anh", "nguon", "thoi_gian",
            "vat_chuan", "phuong_phap", "nan_phoi_canh",
            "px_per_cm", "goc_nghieng", "dai_cm", "rong_cm", "carton_size", "ghi_chu",
        ])
    else:
        df = pd.DataFrame(records)
        if "ma_van_don" not in df.columns:
            df["ma_van_don"] = ""
        if "carton_size" not in df.columns:
            df["carton_size"] = ""
        df["ghi_chu"] = [
            ";  ".join(x for x in (a, b) if x)
            for a, b in zip(df.get("loi", [""] * len(df)), df.get("canh_bao", [""] * len(df)))
        ]
        df.insert(0, "stt", range(1, len(df) + 1))
    return build_excel(df, tariff=None)


def measure_bytes(
    data: bytes,
    aruco_cm: float = M.DEFAULT_ARUCO_CM,
    box_h: float = 0.0,
    ref_mode: str = "auto",
    model_path: str | None = DEFAULT_MODEL,
    db_path: Path | str | None = None,
    filename: str = "",
    save: bool = True,
    update_id: int | None = None,
) -> dict:
    """Đo ảnh từ bytes với cùng tham số mặc định với parcel_app/app.py và lưu lịch sử + thumbnail vào SQLite."""
    focal_35mm = M.extract_focal_length_35mm(data)
    yolo = model_path if (model_path and Path(model_path).exists()) else None
    with LOCK:
        r = M.measure(
            M.imread_bytes(data),
            ref_mode=ref_mode,
            aruco_dict="DICT_4X4_50",
            aruco_cm=aruco_cm,
            use_rectify=True,
            yolo_model=yolo,
            box_height_cm=box_h or None,
            focal_length_35mm=focal_35mm,
        )

    carton_rec = C.suggest_carton(r.length_cm, r.width_cm, box_h or None) if r.ok else None
    carton_short = carton_rec.short_label if carton_rec is not None else ""

    record_id = None
    saved = False
    duplicate = False
    saved_thumb = ""
    if r.ok and save:
        img_hash = hashlib.md5(data).hexdigest()[:12]
        name = (filename or "").strip() or f"mobile_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        rec = {
            "ma_van_don": r.waybill_code or "",
            "ten_anh": name,
            "nguon": "Điện thoại",
            "thoi_gian": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
            "vat_chuan": r.reference,
            "phuong_phap": r.method,
            "nan_phoi_canh": "Có" if r.rectified else "Không",
            "px_per_cm": r.px_per_cm,
            "goc_nghieng": r.angle_deg,
            "dai_cm": r.length_cm,
            "rong_cm": r.width_cm,
            "cao_cm": float(box_h) if box_h else None,
            "can_nang_kg": None,
            "loi": r.error or "",
            "canh_bao": "; ".join(r.warnings),
            "image_hash": img_hash,
            "thumb_path": "",
            "carton_size": carton_short,
        }
        if update_id is not None:
            saved_thumb = S.save_thumbnail(r.annotated if r.annotated is not None else data, db_path=db_path)
            updated = S.update_record(
                update_id,
                {
                    "ma_van_don": rec["ma_van_don"],
                    "thoi_gian": rec["thoi_gian"],
                    "vat_chuan": rec["vat_chuan"],
                    "phuong_phap": rec["phuong_phap"],
                    "nan_phoi_canh": rec["nan_phoi_canh"],
                    "px_per_cm": rec["px_per_cm"],
                    "goc_nghieng": rec["goc_nghieng"],
                    "dai_cm": rec["dai_cm"],
                    "rong_cm": rec["rong_cm"],
                    "cao_cm": rec["cao_cm"],
                    "loi": rec["loi"],
                    "canh_bao": rec["canh_bao"],
                    "thumb_path": saved_thumb,
                    "carton_size": carton_short,
                },
                db_path=db_path,
                allow_all=True,
            )
            if updated:
                record_id = update_id
                saved = True
            elif S.has_image_hash(img_hash, db_path=db_path):
                # Xoá thumbnail vừa tạo nếu là ảnh trùng
                if saved_thumb:
                    S._unlink_thumbs([saved_thumb], db_path)
                    saved_thumb = ""
                duplicate = True
            else:
                rec["thumb_path"] = saved_thumb
                record_id = S.add_record(rec, db_path=db_path)
                saved = True
        elif S.has_image_hash(img_hash, db_path=db_path):
            duplicate = True
        else:
            saved_thumb = S.save_thumbnail(r.annotated if r.annotated is not None else data, db_path=db_path)
            rec["thumb_path"] = saved_thumb
            record_id = S.add_record(rec, db_path=db_path)
            saved = True

    out = {
        "ok": r.ok,
        "dai": r.length_cm,
        "rong": r.width_cm,
        "cao": float(box_h) if box_h else None,
        "vat_chuan": r.reference,
        "phuong_phap": r.method,
        "ma_van_don": r.waybill_code or "",
        "carton_size": carton_short,
        "carton_label": carton_rec.label if carton_rec is not None else "",
        "carton_tier": carton_rec.tier if carton_rec is not None else "",
        "quality_grade": r.quality_grade,
        "quality_score": r.quality_score,
        "quality_reasons": r.quality_reasons,
        "canh_bao": r.warnings,
        "loi": r.error,
        "anh": None,
        "record_id": record_id,
        "thumb_url": f"/api/thumb/{record_id}" if (record_id and saved_thumb) else None,
        "saved": saved,
        "duplicate": duplicate,
    }
    if r.annotated is not None:
        img = r.annotated
        s = min(1.0, 1600 / max(img.shape[:2]))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        out["anh"] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
    return out


def qr_page(url: str, pin: str | None = None) -> bytes:
    target = f"{url}/?token={quote(pin, safe='')}" if pin else url
    qr = cv2.QRCodeEncoder.create().encode(target)
    qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    qr = cv2.resize(qr, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)
    b64 = base64.b64encode(cv2.imencode(".png", qr)[1]).decode()
    safe_url = html.escape(url, quote=True)
    safe_pin = html.escape(pin, quote=True) if pin else ""
    pin_html = (
        f"<div style='margin:14px auto;padding:12px 18px;max-width:340px;background:#FFFEFB;"
        f"border:1px solid #DDD6C7;border-radius:6px'>"
        f"<div style='font-size:12px;letter-spacing:0.1em;color:#6B665D;text-transform:uppercase'>Mã PIN truy cập LAN</div>"
        f"<div style='font:600 30px ui-monospace,Consolas,monospace;letter-spacing:6px;color:#C2412D;margin-top:4px'>{safe_pin}</div>"
        f"</div>"
        if pin
        else ""
    )
    return f"""<!doctype html><html lang="vi"><meta charset="utf-8"><title>ScanBox Pocket — Kết nối điện thoại</title>
<body style="margin:0;background:#F6F3EC;color:#1B1A17;font:16px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;text-align:center;padding:32px 16px">
<div style="max-width:440px;margin:0 auto;background:#FFFEFB;border:1px solid #DDD6C7;border-radius:8px;padding:28px 22px">
  <div style="font:600 11px ui-monospace,Consolas,monospace;letter-spacing:0.12em;color:#6B665D;text-transform:uppercase">SCANBOX POCKET · LAN</div>
  <h1 style="font:600 26px Georgia,serif;margin:6px 0 10px">Quét mã để mở trên điện thoại</h1>
  <img alt="Mã QR" src="data:image/png;base64,{b64}" style="border:1px solid #DDD6C7;border-radius:6px;max-width:240px;width:100%">
  <p style="margin:14px 0 6px;color:#6B665D">Hoặc nhập địa chỉ trên trình duyệt điện thoại:</p>
  <p style="margin:0 0 10px;font:600 16px ui-monospace,Consolas,monospace">{safe_url}</p>
  {pin_html}
  <p style="font-size:13px;color:#6B665D;margin-top:16px">Điện thoại cần kết nối cùng Wi-Fi với máy tính. Giữ cửa sổ máy chủ mở khi sử dụng.</p>
</div></body></html>""".encode()


class Handler(BaseHTTPRequestHandler):
    timeout = 60

    def _auth_token(self) -> str | None:
        return getattr(self.server, "auth_token", None)

    def _db_path(self) -> Path | str:
        return getattr(self.server, "db_path", S.DB_PATH)

    def _model_path(self) -> str | None:
        return getattr(self.server, "model_path", DEFAULT_MODEL)

    def _is_authenticated(self, query: dict) -> bool:
        expected = self._auth_token()
        if not expected:
            return True
        provided = self.headers.get("X-Auth-Token") or (query.get("token", [""])[0] if query else "")
        if not provided:
            return False
        return hmac.compare_digest(str(provided), str(expected))

    def _require_auth(self, query: dict) -> bool:
        if self._is_authenticated(query):
            return True
        self.reply_json(401, {"ok": False, "loi": "Sai hoặc thiếu mã PIN truy cập.", "auth_required": True})
        return False

    def reply(self, code: int, body: bytes, ctype: str, extra_headers: dict[str, str] | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, code: int, obj: dict):
        self.reply(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _handle_update_history(self, rec_id: int, q: dict):
        if not self._require_auth(q):
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 65536:
                return self.reply_json(413 if size > 65536 else 400, {"ok": False, "loi": "Nội dung cập nhật không hợp lệ."})
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("payload")
        except Exception:
            return self.reply_json(400, {"ok": False, "loi": "Dữ liệu JSON không hợp lệ."})

        cur = S.get_record(rec_id, db_path=self._db_path())
        if cur is None:
            return self.reply_json(404, {"ok": False, "loi": "Không tìm thấy bản ghi."})

        updates: dict = {}
        if "ma_van_don" in payload:
            updates["ma_van_don"] = str(payload["ma_van_don"] or "").strip()[:120]
        dims_changed = False
        for key in ("dai_cm", "rong_cm", "cao_cm"):
            if key in payload:
                val = payload[key]
                if val is None or val == "":
                    updates[key] = None
                else:
                    fv = float(val)
                    if not math.isfinite(fv) or fv < 0 or fv > 500:
                        return self.reply_json(400, {"ok": False, "loi": f"Giá trị {key} không hợp lệ."})
                    updates[key] = round(fv, 2)
                dims_changed = True
        if dims_changed:
            l_v = updates.get("dai_cm", cur.get("dai_cm"))
            w_v = updates.get("rong_cm", cur.get("rong_cm"))
            h_v = updates.get("cao_cm", cur.get("cao_cm"))
            updates["carton_size"] = C.format_carton_short(l_v, w_v, h_v)

        if not updates:
            return self.reply_json(400, {"ok": False, "loi": "Không có trường hợp lệ để cập nhật."})

        ok = S.update_record(rec_id, updates, db_path=self._db_path())
        updated_rec = S.get_record(rec_id, db_path=self._db_path())
        self.reply_json(200 if ok else 404, {"ok": ok, "record": updated_rec})

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path
        q = parse_qs(url.query)

        if path in ("/", "/mobile", "/mobile/"):
            self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/healthz":
            self.reply_json(200, {"ok": True})
        elif path == "/manifest.json":
            self.reply(200, (HERE / "manifest.json").read_bytes(), "application/manifest+json; charset=utf-8")
        elif path == "/icon.svg":
            self.reply(200, (HERE / "icon.svg").read_bytes(), "image/svg+xml; charset=utf-8")
        elif path == "/qr":
            if self.headers.get("CF-Connecting-IP") or self.headers.get("X-Forwarded-For"):
                return self.reply(403, b"Forbidden", "text/plain; charset=utf-8")
            client_ip = self.client_address[0]
            server_ip = self.server.server_address[0]
            allowed_local = {"127.0.0.1", "::1", server_ip, lan_ip()}
            if client_ip not in allowed_local:
                return self.reply(403, b"Forbidden", "text/plain; charset=utf-8")
            pub_url = getattr(self.server, "public_url", None)
            if pub_url:
                base_url = pub_url.rstrip("/")
            else:
                display_ip = lan_ip() if server_ip in ("0.0.0.0", "") else server_ip
                base_url = f"http://{display_ip}:{self.server.server_address[1]}"
            self.reply(200, qr_page(base_url, self._auth_token()), "text/html; charset=utf-8")
        elif path == "/api/auth-status":
            self.reply_json(200, {
                "required": bool(self._auth_token()),
                "authenticated": self._is_authenticated(q),
            })
        elif path == "/api/history":
            if not self._require_auth(q):
                return
            recs = list(reversed(S.load_records(self._db_path())))
            for rec in recs:
                if not rec.get("carton_size") and rec.get("dai_cm") and rec.get("rong_cm"):
                    rec["carton_size"] = C.format_carton_short(rec.get("dai_cm"), rec.get("rong_cm"), rec.get("cao_cm"))
                tpath = S.resolve_thumb_path(rec.get("thumb_path"), db_path=self._db_path())
                rec["has_thumb"] = bool(tpath is not None and tpath.exists())
            self.reply_json(200, {"ok": True, "records": recs})
        elif path.startswith("/api/thumb/"):
            if not self._require_auth(q):
                return
            try:
                rec_id = int(path.rsplit("/", 1)[-1])
            except ValueError:
                return self.reply(400, b"Bad Request", "text/plain; charset=utf-8")
            rec = S.get_record(rec_id, db_path=self._db_path())
            if rec is None:
                return self.reply(404, b"Not Found", "text/plain; charset=utf-8")
            tpath = S.resolve_thumb_path(rec.get("thumb_path"), db_path=self._db_path())
            if tpath is None or not tpath.exists():
                return self.reply(404, b"No Thumbnail", "text/plain; charset=utf-8")
            self.reply(200, tpath.read_bytes(), "image/jpeg")
        elif path.startswith("/api/label/"):
            if not self._require_auth(q):
                return
            try:
                rec_id = int(path.rsplit("/", 1)[-1])
            except ValueError:
                return self.reply(400, b"Bad Request", "text/plain; charset=utf-8")
            rec = S.get_record(rec_id, db_path=self._db_path())
            if rec is None:
                return self.reply(404, b"Not Found", "text/plain; charset=utf-8")
            html_bytes = LBL.render_a6_label_html(rec).encode("utf-8")
            self.reply(200, html_bytes, "text/html; charset=utf-8")
        elif path == "/api/export.xlsx":
            if not self._require_auth(q):
                return
            data = build_excel_from_db(self._db_path())
            fname = f"thong_ke_buu_kien_{datetime.now():%Y%m%d_%H%M}.xlsx"
            self.reply(
                200,
                data,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        else:
            self.reply(404, b"", "text/plain")

    def do_PATCH(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        if not url.path.startswith("/api/history/"):
            return self.reply(404, b"", "text/plain")
        try:
            rec_id = int(url.path.rsplit("/", 1)[-1])
        except ValueError:
            return self.reply_json(400, {"ok": False, "loi": "ID không hợp lệ."})
        self._handle_update_history(rec_id, q)

    def do_DELETE(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        if not url.path.startswith("/api/history/"):
            return self.reply(404, b"", "text/plain")
        if not self._require_auth(q):
            return
        try:
            rec_id = int(url.path.rsplit("/", 1)[-1])
        except ValueError:
            return self.reply_json(400, {"ok": False, "loi": "ID không hợp lệ."})
        deleted = S.delete_record(rec_id, db_path=self._db_path())
        self.reply_json(200 if deleted else 404, {"ok": deleted, "id": rec_id})

    def do_POST(self):
        url = urlsplit(self.path)
        q = parse_qs(url.query)

        if url.path == "/api/history/delete":
            if not self._require_auth(q):
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536:
                    return self.reply_json(413 if size > 65536 else 400, {"ok": False, "loi": "Yêu cầu không hợp lệ."})
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                rec_id = int(payload["id"])
            except Exception:
                return self.reply_json(400, {"ok": False, "loi": "Thiếu ID bản ghi."})
            deleted = S.delete_record(rec_id, db_path=self._db_path())
            return self.reply_json(200 if deleted else 404, {"ok": deleted, "id": rec_id})

        if url.path.startswith("/api/history/"):
            try:
                rec_id = int(url.path.rsplit("/", 1)[-1])
            except ValueError:
                return self.reply_json(400, {"ok": False, "loi": "ID không hợp lệ."})
            return self._handle_update_history(rec_id, q)

        if url.path != "/do":
            return self.reply(404, b"", "text/plain")
        self.close_connection = True
        try:
            size = int(self.headers.get("Content-Length", 0))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_BYTES:
            return self.reply_json(413, {"ok": False, "loi": "Ảnh trống hoặc lớn hơn 30 MB."})
        data = self.rfile.read(size)      # đọc hết ảnh trước khi trả lời, nếu không điện thoại báo mất kết nối
        if not self._require_auth(q):
            return
        try:
            aruco_cm = number(q, "marker", M.DEFAULT_ARUCO_CM, 1, 50)
            box_h = number(q, "cao", 0.0, 0, 200)
            ref_mode = q.get("ref", ["auto"])[0]
            if ref_mode not in VALID_REF_MODES:
                raise ValueError("ref")
            save = q.get("save", ["1"])[0] != "0"
            upd_raw = q.get("update_id", [""])[0]
            update_id = int(upd_raw) if upd_raw.isdigit() else None
            raw_name = q.get("ten", [""])[0] or self.headers.get("X-File-Name", "")
            filename = unquote(raw_name)[:120]
        except ValueError:
            return self.reply_json(
                400,
                {"ok": False, "loi": "Tham số không hợp lệ (marker 1–50 cm, cao 0–200 cm, vật chuẩn auto/aruco/a4)."},
            )
        try:
            res = measure_bytes(
                data,
                aruco_cm=aruco_cm,
                box_h=box_h,
                ref_mode=ref_mode,
                model_path=self._model_path(),
                db_path=self._db_path(),
                filename=filename,
                save=save,
                update_id=update_id,
            )
            self.reply_json(200, res)
        except ConnectionError:
            pass                 # điện thoại đã đóng trang
        except Exception:
            traceback.print_exc()
            self.reply_json(500, {"ok": False, "loi": "Lỗi khi đo ảnh này, thử chụp lại."})


def create_server(host: str, port: int, auth_token: str | None = None,
                  model_path: str | None = DEFAULT_MODEL,
                  db_path: Path | str | None = None,
                  public_url: str | None = None) -> ThreadingHTTPServer:
    S.init_db(db_path)
    server = ThreadingHTTPServer((host, port), Handler)
    server.auth_token = auth_token
    server.model_path = model_path
    server.db_path = S.DB_PATH if db_path is None else db_path
    server.public_url = public_url
    return server


def main():
    ap = argparse.ArgumentParser(description="Máy chủ đo kích thước bưu kiện cho điện thoại (LAN / Cloudflare)")
    ap.add_argument("--host", default=os.environ.get("SCANBOX_HOST", "0.0.0.0"),
                    help="Địa chỉ lắng nghe (mặc định 0.0.0.0 để dùng cả LAN lẫn Cloudflare Tunnel)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--model", default=os.environ.get("SCANBOX_MODEL", DEFAULT_MODEL),
                    help="Đường dẫn model YOLOv8-seg (.pt hoặc .onnx)")
    ap.add_argument("--pin", default=os.environ.get("SCANBOX_PIN"),
                    help="Mã PIN/token bảo vệ truy cập (mặc định tự sinh 4 chữ số)")
    ap.add_argument("--no-pin", action="store_true", help="Tắt yêu cầu mã PIN")
    ap.add_argument("--public-url", default=os.environ.get("SCANBOX_PUBLIC_MOBILE_URL"),
                    help="URL HTTPS công khai (dùng để tạo mã QR đăng nhập qua Internet)")
    ap.add_argument("--no-browser", action="store_true", help="Không tự mở trang QR trên trình duyệt")
    ap.add_argument("--lazy-model", action="store_true", help="Chỉ nạp model khi có ảnh gửi lên (tiết kiệm RAM trên Cloud)")
    args = ap.parse_args()

    auth_token = None if args.no_pin else (args.pin or f"{secrets.randbelow(10000):04d}")
    model_path = args.model if (args.model and Path(args.model).exists()) else None

    if model_path and not args.lazy_model:
        print(f"Đang nạp mô hình ({Path(model_path).name}), chờ một chút...")
        M._predict_seg_batch(model_path, [np.zeros((640, 640, 3), np.uint8)], conf=0.25)
    elif model_path:
        print(f"Sẽ nạp mô hình ({Path(model_path).name}) khi có yêu cầu đo đầu tiên (chế độ tiết kiệm RAM).")
    else:
        print("Không tìm thấy file model YOLO, sẽ dùng xử lý ảnh cổ điển.")

    ip = lan_ip()
    bind_host = args.host or ip
    server = create_server(
        bind_host,
        args.port,
        auth_token=auth_token,
        model_path=model_path,
        public_url=args.public_url,
    )
    url = f"http://{ip}:{args.port}"
    print(f"\nMở trên điện thoại (cùng Wi-Fi): {url}")
    if args.public_url:
        print(f"Đường dẫn công khai (Cloudflare HTTPS): {args.public_url}")
    if auth_token:
        print(f"Mã PIN truy cập: {auth_token}  (quét mã QR sẽ tự động đăng nhập)")
    print(f"Lịch sử đồng bộ trực tiếp với Streamlit tại: {S.DB_PATH}")
    print("Đóng cửa sổ này để tắt app.\n")
    if not args.no_browser:
        webbrowser.open(f"http://127.0.0.1:{args.port}/qr")
    server.serve_forever()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
