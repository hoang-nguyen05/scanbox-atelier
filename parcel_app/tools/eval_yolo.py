"""Đánh giá mô hình YOLOv8n-seg đã fine-tune trong pipeline đo.

python tools/eval_yolo.py <ảnh> --truth 23.5 19 [--out reports/yolo_eval]

Xuất: ảnh đã vẽ cho từng cách tách, bench.csv (thời gian), measure.csv (số đo),
các biểu đồ matplotlib (đường học, tốc độ, so sánh số đo).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import measure as M  # noqa: E402


def bench_yolo(img, model, device, n=20, warm=3):
    from ultralytics import YOLO
    m = YOLO(model, task="segment")
    for _ in range(warm):
        m(img, verbose=False, device=device, imgsz=640, retina_masks=True)
    tot, inf = [], []
    for _ in range(n):
        t = time.perf_counter()
        r = m(img, verbose=False, device=device, imgsz=640, retina_masks=True)[0]
        tot.append((time.perf_counter() - t) * 1000)
        inf.append(r.speed["inference"])
    return dict(total_ms=float(np.mean(tot)), total_p95=float(np.percentile(tot, 95)),
                infer_ms=float(np.mean(inf)), fps=1000 / float(np.mean(tot)))


def bench_pipeline(img, n, **kw):
    M.measure(img, **kw)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        r = M.measure(img, **kw)
        ts.append((time.perf_counter() - t) * 1000)
    return r, float(np.mean(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--truth", nargs=2, type=float, metavar=("DAI", "RONG"))
    ap.add_argument("--marker", type=float, default=4.6)
    ap.add_argument("--model", default=str(APP / "models" / "best.pt"))
    ap.add_argument("--train-csv", default=str(APP / "models" / "yolov8n_seg" / "results.csv"))
    ap.add_argument("--out", default=str(APP / "reports" / "yolo_eval"))
    ap.add_argument("-n", type=int, default=20)
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import torch

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(a.image)
    onnx = str(Path(a.model).with_suffix(".onnx"))

    # ---- 1) số đo theo từng cách tách
    rows = []
    variants = [("Cổ điển", None, None), ("YOLO .pt", a.model, None)]
    if Path(onnx).exists():
        variants.append(("YOLO .onnx", onnx, None))
    for name, model, _ in variants:
        r, ms = bench_pipeline(img, 3, aruco_cm=a.marker, yolo_model=model)
        row = dict(cach=name, ok=r.ok, dai_cm=r.length_cm, rong_cm=r.width_cm, phuong_phap=r.method,
                   pipeline_ms=round(ms, 1), loi=r.error)
        if a.truth and r.ok:
            row["sai_dai_cm"] = round(r.length_cm - a.truth[0], 2)
            row["sai_rong_cm"] = round(r.width_cm - a.truth[1], 2)
        rows.append(row)
        if r.annotated is not None:
            fn = name.replace(" ", "_").replace(".", "")
            cv2.imwrite(str(out / f"annot_{fn}.jpg"), r.annotated)
        print(row)
    dm = pd.DataFrame(rows)
    dm.to_csv(out / "measure.csv", index=False, encoding="utf-8-sig")

    # ---- 2) tốc độ suy luận riêng mô hình
    bench = []
    small = cv2.resize(img, None, fx=1600 / max(img.shape[:2]), fy=1600 / max(img.shape[:2]))
    if torch.cuda.is_available():
        b = bench_yolo(small, a.model, 0, a.n)
        bench.append(dict(cau_hinh=f".pt GPU ({torch.cuda.get_device_name(0)})", **b))
    bench.append(dict(cau_hinh=".pt CPU (PyTorch)", **bench_yolo(small, a.model, "cpu", a.n)))
    if Path(onnx).exists():
        bench.append(dict(cau_hinh=".onnx CPU (onnxruntime)", **bench_yolo(small, onnx, "cpu", a.n)))
    db = pd.DataFrame(bench).round(1)
    db.to_csv(out / "bench.csv", index=False, encoding="utf-8-sig")
    print(db.to_string())

    # ---- 3) biểu đồ
    plt.rcParams["font.family"] = "DejaVu Sans"
    # 3a. đường học
    tc = Path(a.train_csv)
    if tc.exists():
        d = pd.read_csv(tc)
        d.columns = [c.strip() for c in d.columns]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        for c, lb in (("train/seg_loss", "train seg"), ("val/seg_loss", "val seg"),
                      ("train/box_loss", "train box"), ("val/box_loss", "val box")):
            ax[0].plot(d["epoch"], d[c], label=lb)
        ax[0].set_title("Loss theo epoch"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
        for c, lb in (("metrics/mAP50(M)", "mAP50 mask"), ("metrics/mAP50-95(M)", "mAP50-95 mask"),
                      ("metrics/mAP50(B)", "mAP50 box")):
            ax[1].plot(d["epoch"], d[c], label=lb)
        ax[1].set_title("mAP trên tập valid"); ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1)
        ax[1].legend(); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=150); plt.close(fig)

    # 3b. tốc độ
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(db))
    ax.barh(y, db["total_ms"], color="#4C78A8")
    for i, v in enumerate(db["total_ms"]):
        ax.text(v, i, f" {v:.0f} ms ({1000 / v:.1f} FPS)", va="center")
    ax.set_yticks(y, db["cau_hinh"]); ax.invert_yaxis()
    ax.set_xlabel("ms / ảnh (tiền xử lý + suy luận + hậu xử lý, imgsz 640)")
    ax.set_title("Tốc độ YOLOv8n-seg trên laptop")
    ax.set_xlim(0, db["total_ms"].max() * 1.45)
    fig.tight_layout(); fig.savefig(out / "speed.png", dpi=150); plt.close(fig)

    # 3c. số đo
    if a.truth:
        ok = dm[dm.ok]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        x = np.arange(len(ok)); wdt = 0.35
        ax.bar(x - wdt / 2, ok["dai_cm"], wdt, label="Dài đo", color="#4C78A8")
        ax.bar(x + wdt / 2, ok["rong_cm"], wdt, label="Rộng đo", color="#F58518")
        ax.axhline(a.truth[0], color="#4C78A8", ls="--", lw=1, label=f"Dài thật {a.truth[0]}")
        ax.axhline(a.truth[1], color="#F58518", ls="--", lw=1, label=f"Rộng thật {a.truth[1]}")
        for i, (L, W) in enumerate(zip(ok["dai_cm"], ok["rong_cm"])):
            ax.text(i - wdt / 2, L, f"{L:.1f}", ha="center", va="bottom")
            ax.text(i + wdt / 2, W, f"{W:.1f}", ha="center", va="bottom")
        ax.set_xticks(x, ok["cach"]); ax.set_ylabel("cm"); ax.set_ylim(0, max(a.truth) * 1.35)
        ax.set_title(f"Số đo trên {Path(a.image).name} (marker {a.marker} cm)")
        ax.legend(loc="upper right", fontsize=8, ncol=2); fig.tight_layout()
        fig.savefig(out / "measure_compare.png", dpi=150); plt.close(fig)

    json.dump(dict(measure=rows, bench=bench), open(out / "summary.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
