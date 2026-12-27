# App đo kích thước bưu kiện qua ảnh

## Chạy
Windows: bấm đúp `run_app.bat` (lần đầu tự tạo `.venv` và cài thư viện).
Hoặc:
```
pip install -r requirements.txt
streamlit run app.py
```

## Chức năng
| Tab | Làm gì |
|---|---|
| Ảnh đơn | Tải 1 ảnh, xem khung bao xoay, dài/rộng cm, thêm vào bảng |
| Hàng loạt | Tải nhiều ảnh, đo tất cả, thêm hết vào bảng |
| Webcam | Chụp 1 khung hình bằng `st.camera_input` rồi đo như ảnh đơn |
| Bảng thống kê | Sửa số đo ngay trên bảng, **Xuất Excel** (sheet Chi tiết, Tổng hợp; thêm sheet Giả định khi bật cước) |

**Phần cước đang tắt mặc định** (app chỉ đo dài/rộng). Muốn xem cước thì bật ô "Ước lượng cước" ở thanh bên:
khi đó mới hiện ô nhập chiều cao/cân nặng, cột cước và sheet Giả định trong Excel.

Thanh bên: chọn vật chuẩn (Tự động / ArUco / A4), bộ mã + cạnh marker, bật/tắt nắn phối cảnh,
đường dẫn model YOLOv8-seg (tuỳ chọn), sửa bảng giá.

## Cách đo (`measure.py`)
1. Tìm vật chuẩn: ArUco (mặc định `DICT_4X4_50`, 5 cm; sửa ở thanh bên) hoặc tờ A4 (tứ giác sáng, tỉ lệ ~1.414). Khi dùng A4: đặt hộp cạnh tờ giấy, không chồng lên nhau. Nhập thêm "Chiều cao hộp" ở thanh bên để bù phần đo dư do mặt hộp cao hơn giấy (giả định ảnh chụp bằng camera chính điện thoại, không cắt ảnh).
2. Nắn phối cảnh: homography từ 4 góc vật chuẩn, để px/cm đều trên mặt sàn.
3. Tách kiện hàng, theo thứ tự ưu tiên:
   - **Khoanh vùng** (người dùng kéo thanh trượt) → GrabCut trong vùng đó. Dùng khi nền rối.
   - **YOLOv8-seg + marker** (marker đặt trên mặt hộp): chạy YOLO trên ảnh gốc và các vùng cắt quanh marker, xoay 4 hướng,
     chỉ giữ mask chứa marker, lấy phần đồng thuận rồi khớp 4 cạnh hộp. Mất khoảng 2~4 giây mỗi ảnh.
   - **YOLOv8-seg** nếu nhập đường dẫn model và đã `pip install ultralytics`.
   - **Cổ điển**: xoá vật chuẩn, tạo 3 loại mặt nạ (cạnh Canny, khác màu so với nền, độ "mịn" bề mặt),
     chấm điểm theo diện tích, độ vuông vức, độ mịn bên trong và việc có chạm mép ảnh không, rồi làm sắc biên bằng GrabCut.
     Mặt nạ "mịn" giúp tách hộp carton khỏi sàn đá vân cùng tông màu.
4. `cv2.minAreaRect` → dài = cạnh lớn, rộng = cạnh nhỏ.

## Giả định (cần Hiếu xác nhận)
- **Bảng giá là GIẢ ĐỊNH**, không phải giá hãng nào: ≤0.5 kg 22.000đ, ≤1 kg 27.000đ, ≤2 kg 35.000đ,
  ≤3 kg 42.000đ, ≤5 kg 55.000đ, sau đó +5.000đ/kg; quá khổ (>100 cm) +20%. Sửa ở thanh bên hoặc `tariff.json`.
- KL quy đổi = D×R×C / 6000; KL tính cước = max(KL thực, KL quy đổi).
- Ảnh 2D không đo được chiều cao → nhập tay; nếu bỏ trống thì dùng **chiều cao mặc định 10 cm** (tắt được).
- Ảnh chụp từ trên xuống, vật chuẩn đặt trên sàn cạnh kiện hàng, không chạm nhau. Mặt trên của hộp cao hơn sàn
  nên ở gần camera hơn → dài/rộng bị đo **lớn hơn** thực tế (càng cao, chụp càng gần thì càng lệch).
  Cách khắc phục: **đặt marker lên nắp hộp** (khuyên dùng), hoặc chụp xa hơn và zoom.
  Ví dụ thực tế cùng một hộp: marker dưới sàn đo ra 28,8 × 23,5 cm, marker trên nắp đo ra 24,7 × 20,8 cm.
- "Cạnh marker" là cạnh ngoài cùng của phần ô đen, không tính viền trắng. Mặc định 5 cm; nếu bản in bị thu nhỏ thì đo lại và sửa ở thanh bên.

## Kiểm thử
```
python tools/make_synthetic.py samples   # tạo 6 ảnh tổng hợp có số đo thật
python tools/eval_samples.py samples      # in MAE / MAPE
python tools/make_aruco.py 0 8            # tạo marker 8 cm để in (300 dpi)
```
Trên ảnh tổng hợp: MAE ≈ 0.14 cm, MAPE ≈ 0.6% (ảnh lý tưởng, chưa phản ánh ảnh thật).

## Việc tiếp theo
- ~~Fine-tune YOLOv8n-seg~~: `models/best.pt` + `best.onnx` là bản 3 từ 20/12/2026 (bản 2 train thêm bằng ảnh thật, mAP50 mask 0,912; xem `../test_irl/train_them/`). Các hộp P1–P12 nằm trong dữ liệu train của bản 3, đừng dùng chúng làm số độ chính xác. Bản 2 (0,914) nằm trong `models/yolov8n_seg_v2/`, bản 1 (0,906) trong `models/yolov8n_seg/`, chép đè lại `models/` nếu muốn quay về. Báo cáo bản 2: `../docs/bao_cao_hieu_nang.docx`; báo cáo cũ của bản 1: `reports/yolo_eval/BAO_CAO.md`.
- Đo liên tục theo thời gian thực bằng `streamlit-webrtc`.
- Tập 100–150 ảnh thật có số đo để tính MAE/MAPE đúng chỉ tiêu.
