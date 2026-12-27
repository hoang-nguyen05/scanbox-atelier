"""Tạo marker ArUco để in đúng kích thước (mặc định 8 cm phần đen, 300 dpi, viền trắng 1 cm).
Cách dùng: python tools/make_aruco.py [id] [cạnh_cm]
Khi in: chọn "Actual size / 100%", sau đó đo lại bằng thước cho chắc."""
import sys
import cv2

mid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cm = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0
dpi = 300
px = int(round(cm / 2.54 * dpi))
border = int(round(1 / 2.54 * dpi))
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
img = cv2.aruco.generateImageMarker(d, mid, px)
img = cv2.copyMakeBorder(img, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
name = f"aruco_4x4_id{mid}_{cm:g}cm_300dpi.png"
cv2.imwrite(name, img)
print("Đã tạo", name, f"({img.shape[1]}x{img.shape[0]} px tại {dpi} dpi)")
