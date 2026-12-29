"""
Ứng dụng web: Dự đoán khả năng khách hàng đăng ký tiền gửi (Bank Marketing).
Chạy cục bộ:  streamlit run app.py
Các mô hình và cấu hình được lấy đúng như trong run_all.py và báo cáo.
"""
import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from run_all import load_data
from scratch_models import DecisionTreeScratch, LogisticRegressionScratch, RandomForestScratch

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "bank-full.csv")
RESULTS = os.path.join(BASE, "results")
SEED = 42

# Cấu hình tốt nhất theo ROC-AUC trên validation (khớp với báo cáo)
CONFIGS = {
    "Hồi quy logistic (tự cài)": (LogisticRegressionScratch, dict(lr=0.5, l2=1e-3, n_iter=1500)),
    "Cây quyết định (tự cài)": (DecisionTreeScratch, dict(max_depth=10, min_samples_leaf=20, random_state=SEED)),
    "Rừng ngẫu nhiên (tự cài)": (RandomForestScratch, dict(n_estimators=50, max_depth=10, min_samples_leaf=10,
                                                         random_state=SEED)),
    "MLP (học sâu)": (MLPClassifier, dict(hidden_layer_sizes=(128, 64, 32), alpha=1e-2, max_iter=200,
                                          learning_rate_init=1e-3, early_stopping=True, n_iter_no_change=10,
                                          random_state=SEED)),
}
MODEL_KEY = {  # tên trong bảng kết quả -> tên hiển thị
    "Logistic (scratch)": "Hồi quy logistic (tự cài)",
    "Decision Tree (scratch)": "Cây quyết định (tự cài)",
    "Random Forest (scratch)": "Rừng ngẫu nhiên (tự cài)",
    "MLP / Deep Learning": "MLP (học sâu)",
}


def _proba(model, X):
    p = model.predict_proba(X)
    return p if p.ndim == 1 else p[:, 1]


@st.cache_resource(show_spinner="Đang huấn luyện các mô hình (lần đầu khoảng 10–20 giây)...")
def train_all():
    X_df, y, num_cols = load_data(DATA)
    raw = pd.read_csv(DATA, sep=";").drop(columns=["duration", "y"])

    idx = np.arange(len(y))
    idx_tr, _ = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    idx_tr, _ = train_test_split(idx_tr, test_size=0.25, stratify=y[idx_tr], random_state=SEED)

    scaler = StandardScaler().fit(X_df.iloc[idx_tr][num_cols])
    X = X_df.copy()
    X[num_cols] = scaler.transform(X_df[num_cols])
    X_tr, y_tr = X.values[idx_tr], y[idx_tr]

    test = pd.read_csv(os.path.join(RESULTS, "test_results.csv")) if os.path.exists(
        os.path.join(RESULTS, "test_results.csv")) else None
    thresholds = {}
    if test is not None:
        for _, r in test.iterrows():
            if r["Model"] in MODEL_KEY:
                thresholds[MODEL_KEY[r["Model"]]] = float(r["Threshold"])

    models = {}
    for name, (cls, cfg) in CONFIGS.items():
        models[name] = cls(**cfg).fit(X_tr, y_tr)
    return {
        "raw": raw, "X_df": X_df, "num_cols": num_cols, "scaler": scaler,
        "models": models, "thresholds": thresholds, "y": y,
    }


def encode_customer(bundle, customer):
    """Ghép một khách hàng mới vào dữ liệu gốc để mã hóa one-hot giống hệt lúc huấn luyện."""
    row = pd.DataFrame([customer])
    full = pd.concat([bundle["raw"], row], ignore_index=True)
    X_full = pd.get_dummies(full, drop_first=True).astype(float)
    X_full = X_full.reindex(columns=bundle["X_df"].columns, fill_value=0.0)
    X_full[bundle["num_cols"]] = bundle["scaler"].transform(X_full[bundle["num_cols"]])
    return X_full.iloc[[-1]].values


st.set_page_config(page_title="Dự đoán đăng ký tiền gửi", layout="wide")
st.title("Dự đoán khả năng khách hàng đăng ký tiền gửi ngân hàng")
st.caption("Bank Marketing (UCI) · 4 mô hình: 3 mô hình tự cài đặt + 1 mạng nơ-ron nhiều lớp (học sâu)")

tab1, tab2, tab3 = st.tabs(["Kết quả mô hình", "Dự đoán cho một khách hàng", "Biểu đồ"])

bundle = train_all()

with tab1:
    st.subheader("Kết quả trên tập test")
    res_path = os.path.join(RESULTS, "test_results.csv")
    if os.path.exists(res_path):
        res = pd.read_csv(res_path)
        cols = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "MSE", "RMSE", "MAE"]
        st.dataframe(res[cols].round(4), width="stretch", hide_index=True)
    else:
        st.info("Chưa có results/test_results.csv. Hãy chạy run_all.py trước.")
    st.markdown(
        "**Cách đọc:** Accuracy gây hiểu lầm vì 88% khách là \"không đăng ký\". Nên xem F1 và ROC-AUC. "
        "Ngưỡng được chọn trên tập validation để tối đa hóa F1."
    )

with tab2:
    st.subheader("Nhập thông tin khách hàng")
    st.write("Cột *duration* (thời lượng cuộc gọi) không được dùng vì chỉ biết sau khi gọi xong.")
    raw = bundle["raw"]
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Tuổi", 18, 100, 40)
        job = st.selectbox("Nghề nghiệp", sorted(raw["job"].unique()))
        marital = st.selectbox("Tình trạng hôn nhân", sorted(raw["marital"].unique()))
        education = st.selectbox("Trình độ học vấn", sorted(raw["education"].unique()))
        default = st.selectbox("Có nợ quá hạn", ["no", "yes"])
    with c2:
        balance = st.number_input("Số dư trung bình (euro)", -10000, 200000, 1000)
        housing = st.selectbox("Có vay mua nhà", ["yes", "no"])
        loan = st.selectbox("Có vay tiêu dùng", ["no", "yes"])
        contact = st.selectbox("Phương thức liên lạc", sorted(raw["contact"].unique()))
        day = st.number_input("Ngày liên lạc", 1, 31, 15)
    with c3:
        month = st.selectbox("Tháng liên lạc", sorted(raw["month"].unique()))
        campaign = st.number_input("Số lần liên lạc trong chiến dịch", 1, 100, 2)
        pdays = st.number_input("Số ngày từ lần liên lạc trước (-1 nếu chưa)", -1, 1000, -1)
        previous = st.number_input("Số lần liên lạc trước chiến dịch", 0, 100, 0)
        poutcome = st.selectbox("Kết quả chiến dịch trước", sorted(raw["poutcome"].unique()))

    if st.button("Dự đoán", type="primary"):
        customer = dict(age=age, job=job, marital=marital, education=education, default=default,
                        balance=balance, housing=housing, loan=loan, contact=contact, day=day, month=month,
                        campaign=campaign, pdays=pdays, previous=previous, poutcome=poutcome)
        x = encode_customer(bundle, customer)
        rows = []
        for name, model in bundle["models"].items():
            p = float(_proba(model, x)[0])
            thr = bundle["thresholds"].get(name, 0.5)
            rows.append({"Mô hình": name, "Xác suất đăng ký": round(p, 4), "Ngưỡng": round(thr, 4),
                         "Kết luận": "Có khả năng đăng ký" if p >= thr else "Ít khả năng đăng ký"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with tab3:
    st.subheader("Hình minh họa")
    figs = [("roc_curves.png", "Đường ROC trên tập test"),
            ("metrics_comparison.png", "So sánh các chỉ số"),
            ("confusion_matrices.png", "Ma trận nhầm lẫn"),
            ("pca_2d.png", "PCA 2D")]
    for fname, title in figs:
        path = os.path.join(RESULTS, "figures", fname)
        if os.path.exists(path):
            st.markdown(f"**{title}**")
            st.image(path, width="stretch")
        else:
            st.info(f"Thiếu hình {fname}. Hãy chạy run_all.py trước.")
