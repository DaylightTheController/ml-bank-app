# Dự đoán khả năng khách hàng đăng ký tiền gửi ngân hàng

Đồ án môn Học máy — bài toán phân loại nhị phân: dự đoán một khách hàng có **đăng ký tiền gửi có kỳ hạn** sau chiến dịch tiếp thị qua điện thoại hay không.

Dữ liệu: **Bank Marketing (UCI)** — `bank-full.csv`, 45.211 mẫu, 16 đặc trưng gốc (41 sau one-hot), nhãn mất cân bằng (11,7% đăng ký).

## Liên kết

- **Ứng dụng web (demo trực tuyến):** https://ml-bank-app-gnqxzhmvjqde7teuaaafm3.streamlit.app/
- **Notebook Google Colab (chạy huấn luyện):** https://colab.research.google.com/drive/1_-g7-gRsvPOgE720bxtuED7VUYXb1-VA?usp=sharing

## Dàn ý báo cáo (Report outline)

1. **Giới thiệu** — mô tả vấn đề, mục tiêu, phương pháp tiếp cận.
2. **Dữ liệu** — nguồn, các đặc trưng, tiền xử lý (bỏ `duration`, one-hot, chuẩn hóa).
3. **Phương pháp và thuật toán** — các thuật toán, tinh chỉnh tham số, chiến lược đánh giá.
4. **Kết quả và so sánh** — bảng kết quả trên test, biểu đồ ROC / ma trận nhầm lẫn / so sánh chỉ số / PCA.
5. **Thảo luận** — phân tích kết quả, ưu và nhược điểm từng mô hình.
6. **Kết luận và đề xuất** — tóm tắt và hướng cải tiến.
7. **Phụ lục** — mã nguồn và tài liệu tham khảo.

## Cấu trúc thư mục

```
ml-bank-app/
├── data/bank-full.csv       dữ liệu Bank Marketing (UCI)
├── scratch_models.py        Logistic, Cây quyết định, Rừng ngẫu nhiên — tự cài bằng numpy
├── run_all.py               tiền xử lý, dò tham số, đánh giá, vẽ hình
├── app.py                   ứng dụng web Streamlit
├── requirements.txt
└── results/                 bảng kết quả (CSV) + thư mục figures (ROC, ma trận nhầm lẫn, PCA...)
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

- Bỏ cột `duration` vì chỉ biết sau khi đã gọi điện, giữ lại sẽ rò rỉ kết quả.
- Chia 60% train / 20% validation / 20% test, phân tầng theo nhãn.
- Dò tham số trên validation theo ROC-AUC; ngưỡng phân loại chọn trên validation để tối đa hóa F1.
- Chỉ đánh giá một lần trên tập test.
- Chỉ số: Accuracy, Precision, Recall, F1, ROC-AUC, MSE, RMSE, MAE (trên xác suất), thời gian huấn luyện.

## Cách chạy

Huấn luyện và sinh kết quả + biểu đồ:

```bash
pip install -r requirements.txt
python run_all.py --data data/bank-full.csv --out results
```

Chạy ứng dụng web (form nhập thông tin khách → ra dự đoán):

```bash
streamlit run app.py
```

Mở trình duyệt tại http://localhost:8501. Lần đầu mở, ứng dụng huấn luyện các mô hình mất khoảng 10–20 giây.
