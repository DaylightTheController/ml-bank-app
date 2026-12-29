"""
Dự đoán khách hàng đăng ký tiền gửi ngân hàng (Bank Marketing - UCI).

Chạy:  python run_all.py --data data/bank-full.csv --out results
       (thêm --quick để chạy thử nhanh với lưới tham số nhỏ)

Quy trình:
  1. Tiền xử lý: bỏ cột 'duration' (rò rỉ dữ liệu), one-hot biến phân loại, chuẩn hóa biến số.
  2. Chia dữ liệu 60% train / 20% validation / 20% test (phân tầng theo nhãn).
  3. Dò tham số trên validation (chọn theo ROC-AUC) cho từng mô hình.
  4. Đánh giá mô hình tốt nhất của mỗi loại trên tập test.
  5. Xuất bảng kết quả và hình minh họa.
"""
import argparse
import itertools
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from scratch_models import DecisionTreeScratch, LogisticRegressionScratch, RandomForestScratch

warnings.filterwarnings("ignore")


def metrics(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    mse = mean_squared_error(y, proba)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, proba),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAE": mean_absolute_error(y, proba),
    }


def best_threshold(y, proba):
    """Ngưỡng quyết định tối đa hóa F1 trên validation (dữ liệu mất cân bằng nên 0.5 thường không tối ưu)."""
    cand = np.unique(np.quantile(proba, np.linspace(0.5, 0.999, 300)))
    f1s = [f1_score(y, (proba >= t).astype(int), zero_division=0) for t in cand]
    return float(cand[int(np.argmax(f1s))])


def _positive_proba(model, X):
    """Xác suất lớp dương; mô hình scratch trả về vector 1 chiều, sklearn trả về ma trận 2 cột."""
    p = model.predict_proba(X)
    return p if p.ndim == 1 else p[:, 1]


def load_data(path):
    df = pd.read_csv(path, sep=";")
    df = df.drop(columns=["duration"])                 # duration chỉ biết sau khi gọi -> rò rỉ
    y = (df.pop("y").astype(str).str.lower() == "yes").astype(int).values
    X = pd.get_dummies(df, drop_first=True).astype(float)
    num_cols = [c for c in df.select_dtypes(include="number").columns]
    return X, y, num_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bank-full.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    X_df, y, num_cols = load_data(args.data)
    print(f"Dữ liệu: {X_df.shape[0]} mẫu, {X_df.shape[1]} đặc trưng sau one-hot, tỉ lệ dương = {y.mean():.3%}")

    # ---- chia 60/20/20 ----
    idx = np.arange(len(y))
    idx_tr, idx_test = train_test_split(idx, test_size=0.2, stratify=y, random_state=args.seed)
    idx_tr, idx_val = train_test_split(idx_tr, test_size=0.25, stratify=y[idx_tr], random_state=args.seed)

    # ---- chuẩn hóa biến số (fit trên train) ----
    scaler = StandardScaler().fit(X_df.iloc[idx_tr][num_cols])
    X = X_df.copy()
    X[num_cols] = scaler.transform(X_df[num_cols])
    X = X.values
    X_tr, X_val, X_te = X[idx_tr], X[idx_val], X[idx_test]
    y_tr, y_val, y_te = y[idx_tr], y[idx_val], y[idx_test]

    # ---- lưới tham số ----
    if args.quick:
        grids = {
            "Logistic (scratch)": [dict(lr=lr, l2=l2, n_iter=300) for lr, l2 in itertools.product([0.1, 0.5], [0, 1e-2])],
            "Decision Tree (scratch)": [dict(max_depth=d, min_samples_leaf=5) for d in [3, 6]],
            "Random Forest (scratch)": [dict(n_estimators=5, max_depth=6, min_samples_leaf=10)],
            "MLP / Deep Learning": [dict(hidden_layer_sizes=(32,), alpha=1e-3, max_iter=30)],
        }
    else:
        grids = {
            "Logistic (scratch)": [dict(lr=lr, l2=l2, n_iter=1500)
                                   for lr, l2 in itertools.product([0.01, 0.1, 0.5], [0, 1e-3, 1e-2])],
            "Decision Tree (scratch)": [dict(max_depth=d, min_samples_leaf=m)
                                        for d, m in itertools.product([3, 5, 7, 10], [5, 20])],
            "Random Forest (scratch)": [dict(n_estimators=n, max_depth=d, min_samples_leaf=10)
                                        for n, d in itertools.product([25, 50], [6, 10])],
            "MLP / Deep Learning": [dict(hidden_layer_sizes=h, alpha=a, max_iter=200)
                                    for h, a in itertools.product([(64, 32), (128, 64, 32)], [1e-4, 1e-2])],
        }

    def build(name, cfg):
        if name.startswith("Logistic"):
            return LogisticRegressionScratch(**cfg)
        if name.startswith("Decision"):
            return DecisionTreeScratch(random_state=args.seed, **cfg)
        if name.startswith("Random"):
            return RandomForestScratch(random_state=args.seed, **cfg)
        return MLPClassifier(learning_rate_init=1e-3, early_stopping=True, n_iter_no_change=10,
                             random_state=args.seed, **cfg)

    # ---- dò tham số trên validation ----
    tuning_rows = []
    best = {}      # name -> (val_auc, cfg, threshold)
    for name, cfgs in grids.items():
        for cfg in cfgs:
            t0 = time.perf_counter()
            model = build(name, cfg).fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0
            proba = _positive_proba(model, X_val)
            m = metrics(y_val, proba)
            thr = best_threshold(y_val, proba)
            m_thr = metrics(y_val, proba, thr)
            row = {"Model": name, "Config": str(cfg), "FitTime_s": round(fit_time, 2), "Threshold": round(thr, 4)}
            row.update({f"Val_{k}": v for k, v in m.items()})
            row.update({f"Val_thr_{k}": m_thr[k] for k in ["Precision", "Recall", "F1"]})
            tuning_rows.append(row)
            print(f"[val] {name:26s} {str(cfg):62s} AUC={m['ROC_AUC']:.4f} F1(thr)={m_thr['F1']:.4f} ({fit_time:.1f}s)")
            if name not in best or m["ROC_AUC"] > best[name][0]:
                best[name] = (m["ROC_AUC"], cfg, thr)
    pd.DataFrame(tuning_rows).to_csv(os.path.join(args.out, "tuning_validation.csv"), index=False)

    # ---- đánh giá trên test với cấu hình tốt nhất (ngưỡng lấy từ validation) ----
    test_rows, probas, thresholds = [], {}, {}
    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    probas["Baseline (đoán lớp đa số)"] = dummy.predict_proba(X_te)[:, 1]
    thresholds["Baseline (đoán lớp đa số)"] = 0.5
    test_rows.append({"Model": "Baseline (đoán lớp đa số)", "Config": "most_frequent", "Threshold": 0.5,
                      "TrainTime_s": 0.0, **metrics(y_te, probas["Baseline (đoán lớp đa số)"], 0.5)})
    for name, (_, cfg, thr) in best.items():
        t0 = time.perf_counter()
        model = build(name, cfg).fit(X_tr, y_tr)
        t = time.perf_counter() - t0
        proba = _positive_proba(model, X_te)
        probas[name] = proba
        thresholds[name] = thr
        m = metrics(y_te, proba, thr)
        test_rows.append({"Model": name, "Config": str(cfg), "Threshold": round(thr, 4),
                          "TrainTime_s": round(t, 2), **m})
        print(f"[test] {name:26s} thr={thr:.4f} {m}")
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(os.path.join(args.out, "test_results.csv"), index=False)
    print(test_df[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "RMSE", "MAE", "TrainTime_s"]]
          .round(4).to_string(index=False))

    # ---- hình: ROC ----
    plt.figure(figsize=(7, 6))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_te, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("Tỉ lệ dương giả (FPR)")
    plt.ylabel("Tỉ lệ dương thật (TPR)")
    plt.title("Đường ROC trên tập test")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "roc_curves.png"), dpi=130)
    plt.close()

    # ---- hình: ma trận nhầm lẫn ----
    names = [n for n in probas if not n.startswith("Baseline")]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, name in zip(np.atleast_1d(axes), names):
        pred = (probas[name] >= thresholds[name]).astype(int)
        ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=["Không", "Có"]).plot(
            ax=ax, colorbar=False, values_format="d")
        ax.set_title(name, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "confusion_matrices.png"), dpi=130)
    plt.close()

    # ---- hình: so sánh chỉ số ----
    cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    ax = test_df.set_index("Model")[cols].plot(kind="bar", figsize=(10, 5))
    ax.set_ylim(0, 1.05)
    ax.set_title("So sánh các chỉ số phân loại trên tập test")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "metrics_comparison.png"), dpi=130)
    plt.close()

    # ---- hình: giảm chiều PCA 2D ----
    rng = np.random.default_rng(args.seed)
    sub = rng.choice(len(X_te), size=min(3000, len(X_te)), replace=False)
    Z = PCA(n_components=2, random_state=args.seed).fit_transform(X_te[sub])
    plt.figure(figsize=(7, 6))
    for lab, color, text in [(0, "tab:blue", "Không đăng ký"), (1, "tab:orange", "Có đăng ký")]:
        m = y_te[sub] == lab
        plt.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.4, c=color, label=text)
    plt.xlabel("Thành phần chính 1")
    plt.ylabel("Thành phần chính 2")
    plt.title("PCA 2D của tập test (mẫu ngẫu nhiên)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "pca_2d.png"), dpi=130)
    plt.close()

    print(f"\nĐã lưu kết quả vào: {args.out}")


if __name__ == "__main__":
    main()
