"""
Các thuật toán tự cài đặt bằng numpy (không dùng sklearn.linear_model / tree / ensemble):
  - LogisticRegressionScratch : hồi quy logistic, tối ưu bằng gradient descent + L2
  - DecisionTreeScratch       : cây quyết định CART, tiêu chí Gini, tách theo ngưỡng
  - RandomForestScratch       : rừng ngẫu nhiên = bagging các cây DecisionTreeScratch
    + lấy ngẫu nhiên căn bậc hai số đặc trưng tại mỗi nút
"""
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


# ---------------------------------------------------------------------------
# 1. Hồi quy logistic (gradient descent)
# ---------------------------------------------------------------------------
class LogisticRegressionScratch:
    def __init__(self, lr=0.1, n_iter=1500, l2=1e-3, tol=1e-8):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.tol = tol

    def fit(self, X, y):
        n, p = X.shape
        self.w_ = np.zeros(p)
        self.b_ = 0.0
        self.loss_history_ = []
        prev = np.inf
        eps = 1e-12
        for _ in range(self.n_iter):
            p_hat = _sigmoid(X @ self.w_ + self.b_)
            err = p_hat - y                              # đạo hàm của log-loss theo z
            grad_w = X.T @ err / n + self.l2 * self.w_   # gradient L2
            grad_b = err.mean()
            self.w_ -= self.lr * grad_w
            self.b_ -= self.lr * grad_b
            loss = (-np.mean(y * np.log(p_hat + eps) + (1 - y) * np.log(1 - p_hat + eps))
                    + 0.5 * self.l2 * np.sum(self.w_ ** 2))
            self.loss_history_.append(loss)
            if abs(prev - loss) < self.tol:
                break
            prev = loss
        return self

    def predict_proba(self, X):
        return _sigmoid(X @ self.w_ + self.b_)


# ---------------------------------------------------------------------------
# 2. Cây quyết định CART (Gini)
# ---------------------------------------------------------------------------
class _Node:
    __slots__ = ("is_leaf", "feature", "threshold", "left", "right", "proba")


class DecisionTreeScratch:
    def __init__(self, max_depth=5, min_samples_leaf=1, min_samples_split=2,
                 max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features      # None = dùng toàn bộ đặc trưng
        self.random_state = random_state

    def fit(self, X, y):
        self.rng_ = np.random.default_rng(self.random_state)
        self.n_features_ = X.shape[1]
        self.root_ = self._build(X, y, depth=0)
        return self

    def _build(self, X, y, depth):
        n = len(y)
        pos = float(y.sum())
        node = _Node()
        node.is_leaf = True
        node.feature = -1
        node.threshold = 0.0
        node.left = node.right = None
        node.proba = pos / n
        if depth >= self.max_depth or n < self.min_samples_split or pos == 0 or pos == n:
            return node

        feats = np.arange(self.n_features_)
        if self.max_features is not None:
            feats = self.rng_.choice(feats, size=self.max_features, replace=False)

        f, thr = self._best_split(X, y, feats)
        if f is None:
            return node

        mask = X[:, f] <= thr
        node.is_leaf = False
        node.feature = f
        node.threshold = thr
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X, y, feats):
        n = len(y)
        total_pos = y.sum()
        best_score, best_f, best_thr = np.inf, None, None
        for f in feats:
            x = X[:, f]
            order = np.argsort(x, kind="mergesort")
            xs, ys = x[order], y[order]
            left_pos = np.cumsum(ys)[:-1]            # số dương bên trái khi tách sau vị trí i
            left_n = np.arange(1, n)
            right_n = n - left_n
            right_pos = total_pos - left_pos
            valid = xs[1:] > xs[:-1]                 # chỉ tách giữa hai giá trị khác nhau
            valid &= (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
            if not valid.any():
                continue
            pl = left_pos / left_n
            pr = right_pos / right_n
            # Gini có trọng số = (n_L * Gini_L + n_R * Gini_R) / n, với Gini nhị phân = 2p(1-p)
            score = (left_n * 2 * pl * (1 - pl) + right_n * 2 * pr * (1 - pr)) / n
            score = np.where(valid, score, np.inf)
            i = int(np.argmin(score))
            if score[i] < best_score:
                best_score = score[i]
                best_f = int(f)
                best_thr = (xs[i] + xs[i + 1]) / 2.0
        return best_f, best_thr

    def predict_proba(self, X):
        out = np.empty(len(X))
        self._predict_node(self.root_, X, np.arange(len(X)), out)
        return out

    def _predict_node(self, node, X, idx, out):
        if node.is_leaf or len(idx) == 0:
            out[idx] = node.proba
            return
        m = X[idx, node.feature] <= node.threshold
        self._predict_node(node.left, X, idx[m], out)
        self._predict_node(node.right, X, idx[~m], out)


# ---------------------------------------------------------------------------
# 3. Rừng ngẫu nhiên (bagging + random feature subset)
# ---------------------------------------------------------------------------
class RandomForestScratch:
    def __init__(self, n_estimators=50, max_depth=8, min_samples_leaf=10, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        n, p = X.shape
        mf = max(1, int(np.sqrt(p)))
        self.trees_ = []
        for _ in range(self.n_estimators):
            boot = rng.integers(0, n, n)              # lấy mẫu bootstrap có hoàn lại
            tree = DecisionTreeScratch(max_depth=self.max_depth,
                                       min_samples_leaf=self.min_samples_leaf,
                                       max_features=mf,
                                       random_state=int(rng.integers(1_000_000_000)))
            tree.fit(X[boot], y[boot])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)
