"""Tạo ảnh thử tổng hợp: nền sàn + hộp xoay kích thước biết trước + vật chuẩn (ArUco 8 cm / A4)."""
import sys, json
from pathlib import Path
import cv2
import numpy as np

PPC = 20.0  # px/cm trên mặt phẳng "thật"


def scene(box_cm, angle, ref="aruco", persp=0.0, seed=0, size_cm=(80, 60)):
    rng = np.random.default_rng(seed)
    W, H = int(size_cm[0] * PPC), int(size_cm[1] * PPC)
    img = np.full((H, W, 3), (95, 110, 120), np.uint8)
    img = cv2.add(img, rng.integers(0, 25, (H, W, 3), dtype=np.uint8))
    img = cv2.GaussianBlur(img, (5, 5), 0)
    # vật chuẩn ở góc trái trên
    if ref == "aruco":
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        s = int(8 * PPC)
        mk = cv2.aruco.generateImageMarker(d, 7, s)
        q = int(1 * PPC)  # viền trắng 1 cm
        img[40 - q:40 + s + q, 40 - q:40 + s + q] = 255
        img[40:40 + s, 40:40 + s] = cv2.cvtColor(mk, cv2.COLOR_GRAY2BGR)
    else:
        a, b = int(21 * PPC), int(29.7 * PPC)
        img[30:30 + b, 30:30 + a] = (245, 245, 245)
    # hộp
    cx, cy = W * 0.62, H * 0.55
    rect = ((cx, cy), (box_cm[0] * PPC, box_cm[1] * PPC), angle)
    pts = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillConvexPoly(img, pts, (70, 140, 190))
    # băng keo giữa hộp (nằm gọn trong hộp)
    a, b = (pts[0] + pts[1]) / 2, (pts[2] + pts[3]) / 2
    a, b = a + (b - a) * 0.08, b - (b - a) * 0.08
    cv2.line(img, tuple(a.astype(int)), tuple(b.astype(int)), (60, 120, 165), 18)
    if persp:
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dx = persp * W
        dst = np.float32([[dx, 0], [W - dx, 0], [W, H], [0, H]])
        M = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, M, (W, H), borderValue=(95, 110, 120))
    return img


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    out.mkdir(parents=True, exist_ok=True)
    cases = [((30, 20), 15, "aruco", 0.0), ((45, 25), -30, "aruco", 0.08),
             ((25, 25), 40, "aruco", 0.0), ((35, 18), 5, "a4", 0.0),
             ((40, 30), 25, "a4", 0.06), ((20, 12), 60, "aruco", 0.04)]
    truth = {}
    for i, (b, a, r, p) in enumerate(cases):
        name = f"synthetic_{i + 1}_{r}.jpg"
        cv2.imwrite(str(out / name), scene(b, a, r, p, seed=i))
        truth[name] = {"dai": max(b), "rong": min(b)}
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=1))
    print("Đã tạo", len(cases), "ảnh trong", out)
