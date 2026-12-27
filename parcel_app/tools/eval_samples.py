"""Đánh giá nhanh sai số trên thư mục ảnh có truth.json {"ten_anh": {"dai":..,"rong":..}}.
Cách dùng: python tools/eval_samples.py samples [--model models/best.pt]"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import measure as M

ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default="samples")
ap.add_argument("--model", default=None, help="Đường dẫn model YOLOv8-seg (.pt hoặc .onnx)")
ap.add_argument("--marker", type=float, default=None, help="Cạnh marker mặc định nếu truth.json không ghi")
args = ap.parse_args()

folder = Path(args.folder)
truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
errs = []
t_start = time.perf_counter()
for name, t in truth.items():
    aruco_cm = t.get("aruco_cm", args.marker if args.marker is not None else M.DEFAULT_ARUCO_CM)
    t0 = time.perf_counter()
    r = M.measure(cv2.imread(str(folder / name)), aruco_cm=aruco_cm, yolo_model=args.model)
    dt_ms = (time.perf_counter() - t0) * 1000
    if not r.ok:
        print(f"{name}: LỖI {r.error} ({dt_ms:.0f} ms)")
        continue
    e = [abs(r.length_cm - t["dai"]), abs(r.width_cm - t["rong"])]
    pe = [e[0] / t["dai"] * 100, e[1] / t["rong"] * 100]
    errs.append((e, pe))
    print(f"{name}: đo {r.length_cm:.2f} x {r.width_cm:.2f} | thật {t['dai']} x {t['rong']} | sai {e[0]:.2f}, {e[1]:.2f} cm ({dt_ms:.0f} ms)")
total_s = time.perf_counter() - t_start
if errs:
    mae = sum(sum(e) for e, _ in errs) / (2 * len(errs))
    mape = sum(sum(p) for _, p in errs) / (2 * len(errs))
    print(f"\nMAE = {mae:.3f} cm, MAPE = {mape:.2f}% trên {len(errs)} ảnh | tổng thời gian {total_s:.3f}s ({total_s / len(errs):.3f}s/ảnh)")
