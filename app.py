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

CONFIGS = {
    "Hồi quy logistic": (LogisticRegressionScratch, dict(lr=0.5, l2=1e-3, n_iter=1500)),
    "Cây quyết định": (DecisionTreeScratch, dict(max_depth=10, min_samples_leaf=20, random_state=SEED)),
    "Rừng ngẫu nhiên": (RandomForestScratch, dict(n_estimators=50, max_depth=10, min_samples_leaf=10,
                                                  random_state=SEED)),
    "MLP (học sâu)": (MLPClassifier, dict(hidden_layer_sizes=(128, 64, 32), alpha=1e-2, max_iter=200,
                                          learning_rate_init=1e-3, early_stopping=True, n_iter_no_change=10,
                                          random_state=SEED)),
}
MODEL_KEY = {
    "Logistic (scratch)": "Hồi quy logistic",
    "Decision Tree (scratch)": "Cây quyết định",
    "Random Forest (scratch)": "Rừng ngẫu nhiên",
    "MLP / Deep Learning": "MLP (học sâu)",
}


def _proba(model, X):
    p = model.predict_proba(X)
    return p if p.ndim == 1 else p[:, 1]


@st.cache_resource(show_spinner="Đang huấn luyện các mô hình (lần đầu khoảng 15–30 giây)...")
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
    thresholds = {}
    res_path = os.path.join(RESULTS, "test_results.csv")
    if os.path.exists(res_path):
        for _, r in pd.read_csv(res_path).iterrows():
            if r["Model"] in MODEL_KEY:
                thresholds[MODEL_KEY[r["Model"]]] = float(r["Threshold"])
    models = {name: cls(**cfg).fit(X_tr, y_tr) for name, (cls, cfg) in CONFIGS.items()}
    return {"raw": raw, "X_df": X_df, "num_cols": num_cols, "scaler": scaler,
            "models": models, "thresholds": thresholds, "y": y}


def encode_customer(bundle, customer):
    row = pd.DataFrame([customer])
    full = pd.concat([bundle["raw"], row], ignore_index=True)
    Xf = pd.get_dummies(full, drop_first=True).astype(float)
    Xf = Xf.reindex(columns=bundle["X_df"].columns, fill_value=0.0)
    Xf[bundle["num_cols"]] = bundle["scaler"].transform(Xf[bundle["num_cols"]])
    return Xf.iloc[[-1]].values


st.set_page_config(page_title="Dự đoán tiền gửi ngân hàng", page_icon="🏦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 2rem; max-width: 1200px; }
.hero {
  background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #9333ea 100%);
  padding: 30px 34px; border-radius: 18px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 10px 30px rgba(79,70,229,.25);
}
.hero h1 { color:#fff; margin:0; font-size:1.8rem; font-weight:800; letter-spacing:-.3px; }
.hero p { color:#ede9fe; margin:8px 0 0; font-size:.98rem; }
.hero .chips { margin-top:14px; }
.hero .chip {
  display:inline-block; background:rgba(255,255,255,.16); color:#fff; border:1px solid rgba(255,255,255,.25);
  padding:5px 12px; border-radius:999px; font-size:.78rem; font-weight:500; margin:4px 6px 0 0;
}
.pcard {
  background:#fff; border:1px solid #eef0f4; border-radius:16px; padding:18px 16px; text-align:center;
  box-shadow:0 4px 16px rgba(17,24,39,.06); height:100%;
}
.pcard .m { font-weight:600; font-size:.9rem; color:#4b5563; min-height:2.4em; }
.pcard .p { font-size:2.1rem; font-weight:800; color:#111827; margin:2px 0; }
.pcard .bar { background:#eef2ff; border-radius:999px; height:9px; overflow:hidden; margin:10px 2px; }
.pcard .fill { height:100%; border-radius:999px; }
.pcard .badge { display:inline-block; padding:5px 14px; border-radius:999px; font-size:.8rem; font-weight:700; }
.note { color:#6b7280; font-size:.86rem; }
footer { visibility:hidden; }
#MainMenu { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🏦 Dự đoán khả năng khách hàng đăng ký tiền gửi</h1>
  <p>Bộ dữ liệu Bank Marketing (UCI) · So sánh 4 mô hình: 3 mô hình tự cài đặt và 1 mạng nơ-ron học sâu</p>
  <div class="chips">
    <span class="chip">Hồi quy logistic</span>
    <span class="chip">Cây quyết định</span>
    <span class="chip">Rừng ngẫu nhiên</span>
    <span class="chip">MLP · Học sâu</span>
  </div>
</div>
""", unsafe_allow_html=True)

bundle = train_all()

tab_pred, tab_res, tab_fig = st.tabs(["🔮 Dự đoán khách hàng", "📊 Kết quả mô hình", "📈 Biểu đồ"])

with tab_pred:
    st.markdown("#### Nhập thông tin khách hàng")
    st.markdown('<p class="note">Cột <i>duration</i> (thời lượng cuộc gọi) không dùng vì chỉ biết sau khi gọi xong.</p>',
                unsafe_allow_html=True)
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

    if st.button("🔮 Dự đoán", type="primary", width="stretch"):
        customer = dict(age=age, job=job, marital=marital, education=education, default=default,
                        balance=balance, housing=housing, loan=loan, contact=contact, day=day, month=month,
                        campaign=campaign, pdays=pdays, previous=previous, poutcome=poutcome)
        x = encode_customer(bundle, customer)
        st.markdown("#### Kết quả dự đoán theo từng mô hình")
        cols = st.columns(4)
        yes_count = 0
        for col, (name, model) in zip(cols, bundle["models"].items()):
            p = float(_proba(model, x)[0])
            thr = bundle["thresholds"].get(name, 0.5)
            yes = p >= thr
            yes_count += int(yes)
            fill = "#22c55e" if yes else "#cbd5e1"
            bg, fg, txt = ("#dcfce7", "#166534", "Có khả năng đăng ký") if yes else \
                          ("#f1f5f9", "#64748b", "Ít khả năng")
            col.markdown(f"""
            <div class="pcard">
              <div class="m">{name}</div>
              <div class="p">{p:.0%}</div>
              <div class="bar"><div class="fill" style="width:{p*100:.0f}%;background:{fill}"></div></div>
              <div class="badge" style="background:{bg};color:{fg}">{txt}</div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("")
        if yes_count >= 3:
            st.success(f"**{yes_count}/4 mô hình** cho rằng khách này **có khả năng đăng ký** — nên ưu tiên gọi.")
        elif yes_count == 0:
            st.info("**Cả 4 mô hình** cho rằng khách này ít khả năng đăng ký.")
        else:
            st.warning(f"Các mô hình **chưa thống nhất** ({yes_count}/4 nói có) — trường hợp khó.")

with tab_res:
    res_path = os.path.join(RESULTS, "test_results.csv")
    if os.path.exists(res_path):
        res = pd.read_csv(res_path)
        models_only = res[res["Model"] != "Baseline (đoán lớp đa số)"]
        best = models_only.loc[models_only["F1"].idxmax()]
        k1, k2, k3 = st.columns(3)
        k1.metric("Mô hình tốt nhất (theo F1)", MODEL_KEY.get(best["Model"], best["Model"]))
        k2.metric("F1 cao nhất", f"{models_only['F1'].max():.3f}")
        k3.metric("ROC-AUC cao nhất", f"{models_only['ROC_AUC'].max():.3f}")
        st.markdown("#### Bảng chỉ số trên tập test")
        show = res.copy()
        show["Model"] = show["Model"].map(lambda m: MODEL_KEY.get(m, m))
        cols = ["Model", "Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "MSE", "RMSE", "MAE"]
        sty = show[cols].style.format({c: "{:.3f}" for c in cols[1:]}) \
            .highlight_max(subset=["F1", "ROC_AUC", "Recall", "Precision"], color="#dcfce7") \
            .highlight_min(subset=["RMSE", "MAE", "MSE"], color="#dbeafe")
        st.dataframe(sty, width="stretch", hide_index=True)
        st.markdown('<p class="note">Dữ liệu mất cân bằng (11,7% đăng ký) nên Accuracy gây hiểu lầm — '
                    'so sánh bằng F1 và ROC-AUC. Ngưỡng chọn trên validation để tối đa F1.</p>',
                    unsafe_allow_html=True)
    else:
        st.info("Chưa có results/test_results.csv — hãy chạy run_all.py trước.")

with tab_fig:
    st.markdown("#### Biểu đồ đánh giá")
    figs = [("roc_curves.png", "Đường ROC trên tập test"),
            ("confusion_matrices.png", "Ma trận nhầm lẫn"),
            ("metrics_comparison.png", "So sánh các chỉ số"),
            ("pca_2d.png", "PCA giảm chiều 2D")]
    avail = [(f, t) for f, t in figs if os.path.exists(os.path.join(RESULTS, "figures", f))]
    row = st.columns(2)
    for i, (fname, title) in enumerate(avail):
        with row[i % 2]:
            st.markdown(f"**{title}**")
            st.image(os.path.join(RESULTS, "figures", fname), width="stretch")
        if i % 2 == 1 and i < len(avail) - 1:
            row = st.columns(2)
    if avail:
        st.divider()
        st.markdown("##### 🔍 Xem phóng to")
        pick = st.selectbox("Chọn một biểu đồ để xem lớn", [t for _, t in avail])
        fsel = {t: f for f, t in avail}[pick]
        st.image(os.path.join(RESULTS, "figures", fsel), width="stretch")
