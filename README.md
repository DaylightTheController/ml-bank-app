# Dự đoán khả năng khách hàng đăng ký tiền gửi ngân hàng

Dữ liệu: Bank Marketing (UCI) — file `bank-full.csv` (phân cách bằng dấu `;`).

## Cấu trúc

```
bank_project/
├── data/bank-full.csv        # đặt file dữ liệu vào đây
├── scratch_models.py         # Logistic, Cây quyết định, Rừng ngẫu nhiên — tự cài bằng numpy
├── run_all.py                # tiền xử lý, dò tham số, đánh giá, vẽ hình
├── requirements.txt
└── results/                  # tạo ra khi chạy
    ├── tuning_validation.csv # kết quả dò tham số trên validation
    ├── test_results.csv      # kết quả cuối trên tập test
    └── figures/              # ROC, ma trận nhầm lẫn, so sánh chỉ số, PCA 2D
```

## Cách chạy

```bash
pip install -r requirements.txt
python run_all.py --data data/bank-full.csv --out results
```

## Phương pháp

| Mô hình | Cách cài đặt | Tham số dò |
|---|---|---|
| Hồi quy logistic | Tự code (gradient descent + L2) | learning rate, hệ số L2 |
| Cây quyết định | Tự code (CART, tiêu chí Gini) | độ sâu tối đa, số mẫu tối thiểu mỗi lá |
| Rừng ngẫu nhiên | Tự code (bagging + lấy ngẫu nhiên √p đặc trưng mỗi nút) | số cây, độ sâu |
| Mạng nơ-ron nhiều lớp (Deep Learning) | sklearn `MLPClassifier` | kích thước lớp ẩn, hệ số alpha (L2) |
| Baseline | sklearn `DummyClassifier` (đoán lớp đa số) | — |

## Quy trình đánh giá

- Bỏ cột `duration` vì giá trị này chỉ biết sau khi đã gọi điện, nếu giữ lại sẽ rò rỉ kết quả.
- Chia 60% train / 20% validation / 20% test, phân tầng theo nhãn.
- Dò tham số trên validation theo ROC-AUC; ngưỡng phân loại được chọn trên validation để tối đa hóa F1.
- Chỉ đánh giá một lần trên tập test.
- Chỉ số: Accuracy, Precision, Recall, F1, ROC-AUC, MSE, RMSE, MAE (trên xác suất dự đoán), thời gian huấn luyện.

## Chạy ứng dụng web

```bash
pip install -r requirements.txt
streamlit run app.py
```

Mở trình duyệt tại http://localhost:8501. Ứng dụng có ba tab: kết quả mô hình, form dự đoán cho một khách hàng, và các biểu đồ. Lần đầu mở, ứng dụng huấn luyện các mô hình mất khoảng 10–20 giây.

## Deploy lên Streamlit Community Cloud (miễn phí)

1. Tạo tài khoản GitHub (nếu chưa có) và tạo một repository mới, ví dụ `bank-marketing-app`.
2. Đẩy toàn bộ thư mục `bank_project/` lên repository, gồm: `app.py`, `scratch_models.py`, `run_all.py`, `requirements.txt`, `data/bank-full.csv`, và thư mục `results/`. Dữ liệu khoảng 4,4 MB nên nằm trong giới hạn của GitHub.
3. Truy cập https://share.streamlit.io, đăng nhập bằng GitHub, bấm **Create app** rồi chọn:
   - Repository: repo vừa tạo
   - Branch: `main`
   - Main file path: `app.py`
4. Bấm **Deploy**. Sau vài phút bạn có một đường link công khai để nộp cho thầy.

Không cần cấu hình thêm vì `requirements.txt` đã liệt kê đủ thư viện.
