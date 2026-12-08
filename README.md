# VN-Stock AI Pro v2 — Dự báo xác suất bằng học máy

Bản viết lại hoàn toàn. Khác biệt chính so với bản cũ:

| Bản cũ | Bản mới |
|---|---|
| Sóng Elliott, Ichimoku, Fibo vẽ từ giá có sẵn | Mô hình học máy (Gradient Boosting) học từ ~10 năm dữ liệu của 30 mã VN30 |
| Chỉ dùng giá | Giá + khối lượng + VN-Index + độ rộng thị trường + **khối ngoại** + **P/E, P/B, ROE** |
| "Thắng 89.5%" không kiểm chứng | Kiểm thử **walk-forward**: chỉ dùng quá khứ để dự báo tương lai chưa thấy, so với cách đoán đơn giản |
| Kết luận cứng (mua/bán) | **Xác suất** tăng sau 5/10/20 phiên + **vùng giá** 10%–90% |
| Không biết đúng sai | **Nhật ký dự báo**: lưu mọi dự báo, tự chấm điểm khi đến hạn |

> Không mô hình nào dự báo chính xác giá cổ phiếu. Với dữ liệu thật, mô hình tốt
> thường chỉ đúng khoảng 52–58%. Web hiển thị con số thật, kể cả khi nó không đẹp.

## Cấu trúc

```
backend/
  config.py     cấu hình (rổ mã, khung dự báo, tham số kiểm thử)
  data.py       lấy dữ liệu: vnstock (VCI/TCBS) → VNDirect, có lưu đệm
  features.py   34 đặc trưng, không nhìn trước tương lai
  model.py      phân loại xác suất (có hiệu chỉnh) + hồi quy phân vị + giải thích
  backtest.py   kiểm thử walk-forward, bảng hiệu chỉnh, chiến lược minh hoạ
  service.py    điều phối, huấn luyện lại tự động, nhật ký SQLite
  app.py        API FastAPI
static/         giao diện (HTML/CSS/JS, biểu đồ lightweight-charts)
tests/          kiểm tra bằng dữ liệu giả lập
```

## Chạy trên máy (Windows)

Cần Python 3.10+. Nháy đúp `run_windows.bat`, hoặc:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Mở http://localhost:8000. **Lần đầu** mất khoảng 3–6 phút để tải dữ liệu 30 mã và
huấn luyện (thanh trạng thái góc trên hiển thị tiến độ). Kiểm thử walk-forward chạy
tiếp ở nền thêm vài phút. Những lần sau dùng lại dữ liệu và mô hình đã lưu trong `data/`.

## Đưa lên Render

1. Đẩy thư mục này lên một repo GitHub.
2. Trên Render: **New → Blueprint** và chọn repo (đã có sẵn `render.yaml`), hoặc
   **New → Web Service** với:
   - Build: `pip install -r requirements.txt`
   - Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`

Lưu ý:
- Gói miễn phí của Render xoá ổ đĩa mỗi lần deploy/khởi động lại → mô hình phải
  huấn luyện lại và **nhật ký dự báo bị mất**. Muốn giữ, gắn một Persistent Disk và
  đặt biến môi trường `DATA_DIR` trỏ vào đó.
- Một số nguồn dữ liệu chứng khoán VN đôi khi chặn IP nước ngoài. Nếu trạng thái
  báo lỗi tải dữ liệu, hãy chạy trên máy ở Việt Nam hoặc thử lại sau.

## Kiểm tra lõi mô hình

```
python -m tests.test_synthetic
```

Bài kiểm tra tạo dữ liệu giả lập và xác nhận:
1. Với giá ngẫu nhiên thuần, mô hình **không** "đoán đúng" (AUC ≈ 0,5) → không rò rỉ dữ liệu tương lai.
2. Khi có tín hiệu ẩn trong dòng tiền khối ngoại, mô hình phát hiện được và chỉ ra đúng yếu tố đó.

## Cách đọc kết quả

- **Xác suất tăng**: 50% = không biết. Trên 55% hoặc dưới 45% mới đáng chú ý.
- **AUC**: 0,50 là đoán mò. Với cổ phiếu, 0,53–0,56 đã là lợi thế thật.
- **Bảng hiệu chỉnh**: nếu mô hình nói 60% mà thực tế chỉ tăng 50% thì đừng tin con số 60%.
- **Yếu tố tác động**: mỗi yếu tố đang cộng/trừ bao nhiêu điểm phần trăm xác suất so với mức bình thường.

## Hướng nâng cấp tiếp

- Thêm dữ liệu tự doanh, lãi suất liên ngân hàng, tỷ giá.
- Mở rộng rổ huấn luyện ra VN100 (nhiều dữ liệu hơn, nhưng chạy chậm hơn).
- Thử LightGBM và chọn tham số bằng walk-forward.
