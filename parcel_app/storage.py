"""Lưu trữ lịch sử đo cục bộ bằng SQLite để dùng chung giữa Streamlit và Mobile App."""
from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

DB_PATH = Path(__file__).with_name("history.db")
THUMBS_DIR = Path(__file__).with_name("thumbs")

RECORD_COLUMNS = (
    "ma_van_don",
    "ten_anh",
    "nguon",
    "thoi_gian",
    "vat_chuan",
    "phuong_phap",
    "nan_phoi_canh",
    "px_per_cm",
    "goc_nghieng",
    "dai_cm",
    "rong_cm",
    "cao_cm",
    "can_nang_kg",
    "loi",
    "canh_bao",
    "image_hash",
    "thumb_path",
    "carton_size",
)

EDITABLE_COLUMNS = {
    "ma_van_don",
    "dai_cm",
    "rong_cm",
    "cao_cm",
    "can_nang_kg",
    "loi",
    "canh_bao",
    "carton_size",
}
ALL_UPDATABLE_COLUMNS = set(RECORD_COLUMNS)

_TEXT_COLUMNS = (
    "ma_van_don",
    "ten_anh",
    "nguon",
    "thoi_gian",
    "loi",
    "canh_bao",
    "image_hash",
    "thumb_path",
    "carton_size",
)


def _resolve_path(db_path: Path | str | None) -> Path:
    return Path(DB_PATH if db_path is None else db_path)


def thumbs_dir_for_db(db_path: Path | str | None = None) -> Path:
    resolved = _resolve_path(db_path)
    if resolved.resolve() == DB_PATH.resolve():
        return THUMBS_DIR
    return resolved.parent / "thumbs"


def resolve_thumb_path(thumb_path: str | None, db_path: Path | str | None = None) -> Path | None:
    """Giải đường dẫn file thumbnail an toàn từ giá trị lưu trong DB."""
    raw = (thumb_path or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.exists() else None
    tdir = thumbs_dir_for_db(db_path)
    cand = tdir / p.name
    if cand.exists():
        return cand
    cand2 = _resolve_path(db_path).parent / p
    if cand2.exists():
        return cand2
    return None


def save_thumbnail(
    img_or_bytes: np.ndarray | bytes | bytearray | None,
    db_path: Path | str | None = None,
    max_side: int = 320,
    quality: int = 82,
    thumbs_dir: Path | str | None = None,
) -> str:
    """Lưu ảnh thu nhỏ JPEG (mặc định tối đa 320px) vào thư mục thumbs và trả về tên file."""
    if img_or_bytes is None:
        return ""
    if isinstance(img_or_bytes, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(img_or_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        img = img_or_bytes
    if img is None or img.size == 0:
        return ""

    h, w = img.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 1.0:
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    out_dir = Path(thumbs_dir) if thumbs_dir is not None else thumbs_dir_for_db(db_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"thumb_{uuid.uuid4().hex[:12]}.jpg"
    out_path = out_dir / fname
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return ""
    out_path.write_bytes(buf.tobytes())
    return fname if thumbs_dir is None else str(out_path)


def _unlink_thumbs(thumb_paths: list[str], db_path: Path | str | None = None) -> None:
    for tp in thumb_paths:
        resolved = resolve_thumb_path(tp, db_path)
        if resolved is not None:
            try:
                resolved.unlink(missing_ok=True)
            except OSError:
                pass


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ma_van_don TEXT DEFAULT '',
            ten_anh TEXT DEFAULT '',
            nguon TEXT DEFAULT '',
            thoi_gian TEXT DEFAULT '',
            vat_chuan TEXT,
            phuong_phap TEXT,
            nan_phoi_canh TEXT DEFAULT 'Không',
            px_per_cm REAL,
            goc_nghieng REAL,
            dai_cm REAL,
            rong_cm REAL,
            cao_cm REAL,
            can_nang_kg REAL,
            loi TEXT DEFAULT '',
            canh_bao TEXT DEFAULT '',
            image_hash TEXT DEFAULT '',
            thumb_path TEXT DEFAULT '',
            carton_size TEXT DEFAULT ''
        )
        """
    )
    # Migration an toàn: bổ sung mọi cột còn thiếu từ schema cũ
    schema_cols = (
        ("ma_van_don", "TEXT DEFAULT ''"),
        ("ten_anh", "TEXT DEFAULT ''"),
        ("nguon", "TEXT DEFAULT ''"),
        ("thoi_gian", "TEXT DEFAULT ''"),
        ("vat_chuan", "TEXT"),
        ("phuong_phap", "TEXT"),
        ("nan_phoi_canh", "TEXT DEFAULT 'Không'"),
        ("px_per_cm", "REAL"),
        ("goc_nghieng", "REAL"),
        ("dai_cm", "REAL"),
        ("rong_cm", "REAL"),
        ("cao_cm", "REAL"),
        ("can_nang_kg", "REAL"),
        ("loi", "TEXT DEFAULT ''"),
        ("canh_bao", "TEXT DEFAULT ''"),
        ("image_hash", "TEXT DEFAULT ''"),
        ("thumb_path", "TEXT DEFAULT ''"),
        ("carton_size", "TEXT DEFAULT ''"),
    )
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(measurements)")}
    for col, col_type in schema_cols:
        if col not in existing:
            conn.execute(f"ALTER TABLE measurements ADD COLUMN {col} {col_type}")


@contextmanager
def _session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    path = _resolve_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        with conn:
            _ensure_schema(conn)
            yield conn
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    with _session(db_path):
        pass


def _normalize_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    for k in _TEXT_COLUMNS:
        if d.get(k) is None:
            d[k] = ""
    return d


def load_records(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    with _session(db_path) as conn:
        rows = conn.execute("SELECT * FROM measurements ORDER BY id ASC").fetchall()
    return [_normalize_row(r) for r in rows]


def get_record(record_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    with _session(db_path) as conn:
        row = conn.execute("SELECT * FROM measurements WHERE id = ?", (int(record_id),)).fetchone()
    return _normalize_row(row) if row is not None else None


def add_record(record: dict[str, Any], db_path: Path | str | None = None) -> int:
    vals = [record.get(col, "" if col in _TEXT_COLUMNS else None) for col in RECORD_COLUMNS]
    placeholders = ", ".join("?" for _ in RECORD_COLUMNS)
    cols_sql = ", ".join(RECORD_COLUMNS)
    with _session(db_path) as conn:
        cur = conn.execute(f"INSERT INTO measurements ({cols_sql}) VALUES ({placeholders})", vals)
        return int(cur.lastrowid)


def update_record(
    record_id: int,
    fields: dict[str, Any],
    db_path: Path | str | None = None,
    *,
    allow_all: bool = False,
) -> bool:
    allowed = ALL_UPDATABLE_COLUMNS if allow_all else EDITABLE_COLUMNS
    clean = {k: v for k, v in fields.items() if k in allowed}
    if not clean:
        return False
    old_thumb = None
    set_sql = ", ".join(f"{k} = ?" for k in clean)
    vals = list(clean.values()) + [int(record_id)]
    with _session(db_path) as conn:
        if "thumb_path" in clean:
            row = conn.execute("SELECT thumb_path FROM measurements WHERE id = ?", (int(record_id),)).fetchone()
            if row and row["thumb_path"] and row["thumb_path"] != clean["thumb_path"]:
                old_thumb = row["thumb_path"]
        cur = conn.execute(f"UPDATE measurements SET {set_sql} WHERE id = ?", vals)
        ok = cur.rowcount > 0
    if ok and old_thumb:
        _unlink_thumbs([old_thumb], db_path)
    return ok


def delete_record(record_id: int, db_path: Path | str | None = None) -> bool:
    thumbs: list[str] = []
    with _session(db_path) as conn:
        row = conn.execute("SELECT thumb_path FROM measurements WHERE id = ?", (int(record_id),)).fetchone()
        if row and row["thumb_path"]:
            thumbs.append(row["thumb_path"])
        cur = conn.execute("DELETE FROM measurements WHERE id = ?", (int(record_id),))
        ok = cur.rowcount > 0
    if ok and thumbs:
        _unlink_thumbs(thumbs, db_path)
    return ok


def delete_records(record_ids: list[int], db_path: Path | str | None = None) -> int:
    if not record_ids:
        return 0
    ids = [int(i) for i in record_ids]
    placeholders = ", ".join("?" for _ in ids)
    thumbs: list[str] = []
    with _session(db_path) as conn:
        rows = conn.execute(f"SELECT thumb_path FROM measurements WHERE id IN ({placeholders})", ids).fetchall()
        thumbs = [r["thumb_path"] for r in rows if r["thumb_path"]]
        cur = conn.execute(f"DELETE FROM measurements WHERE id IN ({placeholders})", ids)
        n = int(cur.rowcount)
    if n and thumbs:
        _unlink_thumbs(thumbs, db_path)
    return n


def clear_records(db_path: Path | str | None = None) -> None:
    thumbs: list[str] = []
    with _session(db_path) as conn:
        rows = conn.execute("SELECT thumb_path FROM measurements").fetchall()
        thumbs = [r["thumb_path"] for r in rows if r["thumb_path"]]
        conn.execute("DELETE FROM measurements")
    if thumbs:
        _unlink_thumbs(thumbs, db_path)


def has_image_hash(image_hash: str, db_path: Path | str | None = None) -> bool:
    if not image_hash:
        return False
    with _session(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM measurements WHERE image_hash = ? LIMIT 1", (image_hash,)
        ).fetchone()
        return row is not None
