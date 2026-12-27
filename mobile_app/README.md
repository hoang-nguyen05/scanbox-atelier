# App điện thoại đo bưu kiện

Trang web nhỏ cho điện thoại. Ảnh được gửi qua Wi-Fi về laptop, laptop đo bằng `../parcel_app/measure.py` và mô hình trong `../parcel_app/models`, nên số đo giống app Streamlit.

## Cách dùng

1. Trên laptop, bấm đúp `chay_app_dien_thoai.bat`. Nếu Windows hỏi quyền tường lửa, chọn cho phép cả mạng công cộng (Public) khi Wi-Fi đang để chế độ đó.
2. Dùng điện thoại cùng Wi-Fi quét mã QR vừa hiện.
3. Bấm **Chụp ảnh** hoặc **Chọn ảnh có sẵn**.

Muốn có biểu tượng trên điện thoại: trong Chrome, mở menu ba chấm rồi chọn "Thêm vào màn hình chính". Nếu địa chỉ IP của laptop đổi, phải quét lại mã QR.

Mục **Cài đặt** có cạnh marker (mặc định 5 cm) và chiều cao hộp (chỉ dùng khi vật chuẩn là giấy A4 đặt cạnh hộp).

## Giới hạn

- Laptop phải bật và chạy app này; điện thoại không tự đo một mình.
- Không có mật khẩu: ai chung Wi-Fi và biết địa chỉ đều mở được. Đóng cửa sổ đen khi dùng xong.
- Ảnh không được lưu lại trên laptop.
