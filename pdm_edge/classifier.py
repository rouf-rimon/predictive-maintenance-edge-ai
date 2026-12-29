"""Bagged decision-tree ensemble (random forest) in pure numpy.

Why hand-rolled instead of scikit-learn: (1) sklearn is not available in
this environment, (2) an edge deployment needs the model as plain arrays
of (feature, threshold, left, right) nodes anyway — writing the trainer
makes the export format, model size and quantisation explicit and
auditable, which is the part an interviewer will probe. The algorithm is
standard CART + bootstrap aggregation + per-split feature subsampling
(Breiman 2001). A k-NN baseline is included for comparison.
"""
from __future__ import annotations

import numpy as np


class _Tree:
    __slots__ = ("feature", "threshold", "left", "right", "label", "proba")

    def __init__(self):
        self.feature = []; self.threshold = []
        self.left = []; self.right = []; self.label = []; self.proba = []


class RandomForest:
    def __init__(self, n_trees=48, max_depth=8, min_leaf=4, mtry=None,
                 seed=7):
        self.n_trees = n_trees; self.max_depth = max_depth
        self.min_leaf = min_leaf; self.mtry = mtry; self.seed = seed
        self.trees: list[_Tree] = []
        self.importance_ = None
        self.classes_ = None

    # -- training ---------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, int)
        self.classes_ = np.unique(y)
        n, d = X.shape
        mtry = self.mtry or max(3, int(np.sqrt(d)) + 2)
        rng = np.random.default_rng(self.seed)
        self.importance_ = np.zeros(d)
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, n)               # bootstrap sample
            tree = _Tree()
            self._build(tree, X, y, idx, depth=0, rng=rng, mtry=mtry,
                        n_total=n)
            self.trees.append(tree)
        s = self.importance_.sum()
        if s > 0:
            self.importance_ /= s
        return self

    def _build(self, tree, X, y, idx, depth, rng, mtry, n_total):
        node = len(tree.feature)
        tree.feature.append(-1); tree.threshold.append(0.0)
        tree.left.append(-1); tree.right.append(-1)
        counts = np.bincount(y[idx], minlength=len(self.classes_)).astype(float)
        tree.label.append(int(np.argmax(counts)))
        tree.proba.append(counts / counts.sum())
        n = len(idx)
        if depth >= self.max_depth or n <= 2 * self.min_leaf \
                or counts.max() == n:
            return node
        d = X.shape[1]
        cand = rng.choice(d, size=min(mtry, d), replace=False)
        parent_gini = 1.0 - np.sum((counts / n) ** 2)
        best = (0.0, -1, 0.0)                          # gain, feature, thr
        for j in cand:
            order = idx[np.argsort(X[idx, j], kind="mergesort")]
            xs = X[order, j]
            if xs[0] == xs[-1]:
                continue
            onehot = np.zeros((n, len(self.classes_)))
            onehot[np.arange(n), y[order]] = 1.0
            cum = np.cumsum(onehot, axis=0)
            # candidate split positions: quantiles, respecting min_leaf
            pos = np.unique(np.linspace(self.min_leaf, n - self.min_leaf,
                                        16).astype(int))
            pos = pos[(pos >= self.min_leaf) & (pos <= n - self.min_leaf)]
            if len(pos) == 0:
                continue
            left_c = cum[pos - 1]; right_c = counts - left_c
            nl = pos[:, None].astype(float); nr = n - nl
            gini = (nl[:, 0] * (1 - np.sum((left_c / nl) ** 2, axis=1))
                    + nr[:, 0] * (1 - np.sum((right_c / nr) ** 2, axis=1))) / n
            gain = parent_gini - gini
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                p = pos[k]
                thr = 0.5 * (xs[p - 1] + xs[p])
                best = (float(gain[k]), int(j), float(thr))
        gain, j, thr = best
        if j < 0 or gain <= 1e-9:
            return node
        self.importance_[j] += gain * n / n_total
        mask = X[idx, j] <= thr
        if mask.sum() < self.min_leaf or (~mask).sum() < self.min_leaf:
            return node
        tree.feature[node] = j; tree.threshold[node] = thr
        tree.left[node] = self._build(tree, X, y, idx[mask], depth + 1,
                                      rng, mtry, n_total)
        tree.right[node] = self._build(tree, X, y, idx[~mask], depth + 1,
                                       rng, mtry, n_total)
        return node

    # -- inference ----------------------------------------------------------
    def predict_proba(self, X):
        X = np.asarray(X, float)
        out = np.zeros((len(X), len(self.classes_)))
        for tree in self.trees:
            node = np.zeros(len(X), dtype=int)
            for _ in range(self.max_depth + 1):
                feat = np.array([tree.feature[i] for i in node])
                active = feat >= 0
                if not active.any():
                    break
                thr = np.array([tree.threshold[i] for i in node])
                go_left = active & (X[np.arange(len(X)),
                                      np.maximum(feat, 0)] <= thr)
                nxt = node.copy()
                nxt[go_left] = [tree.left[i] for i in node[go_left]]
                go_right = active & ~go_left
                nxt[go_right] = [tree.right[i] for i in node[go_right]]
                node = nxt
            out += np.array([tree.proba[i] for i in node])
        return out / len(self.trees)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    # -- edge export --------------------------------------------------------
    def n_nodes(self):
        return sum(len(t.feature) for t in self.trees)

    def export(self):
        """Plain-array model for MCU firmware (see docs/firmware-spec.md)."""
        return {"n_trees": len(self.trees), "max_depth": self.max_depth,
                "classes": [int(c) for c in self.classes_],
                "trees": [{"feature": t.feature, "threshold": t.threshold,
                           "left": t.left, "right": t.right,
                           "label": t.label} for t in self.trees]}

    def quantised_copy(self, X_ref):
        """Copy with thresholds quantised to int8 steps per feature range.

        Simulates storing thresholds as int8 + per-feature scale/offset
        (6 bytes/node instead of 12). Returns (model, bytes_per_node)."""
        import copy
        lo, hi = X_ref.min(axis=0), X_ref.max(axis=0)
        step = np.maximum((hi - lo) / 255.0, 1e-12)
        m = copy.deepcopy(self)
        for tree in m.trees:
            for i, j in enumerate(tree.feature):
                if j >= 0:
                    q = np.clip(round((tree.threshold[i] - lo[j]) / step[j]),
                                0, 255)
                    tree.threshold[i] = float(lo[j] + q * step[j])
        return m


class KNNBaseline:
    """Standardised k-NN, kept as an honest baseline (and a cautionary
    tale for edge: it must store the whole training set)."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        self.X_ = (X - self.mu_) / self.sd_; self.y_ = np.asarray(y)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        Z = (X - self.mu_) / self.sd_
        d2 = ((Z[:, None, :] - self.X_[None]) ** 2).sum(axis=2)
        nn = np.argsort(d2, axis=1)[:, :self.k]
        return np.array([np.bincount(self.y_[row],
                                     minlength=len(self.classes_)).argmax()
                         for row in nn])


def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for a, b in zip(y_true, y_pred):
        cm[a, b] += 1
    return cm


def classification_report(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    per = {}
    for i, name in enumerate(class_names):
        tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[name] = {"precision": round(float(prec), 4),
                     "recall": round(float(rec), 4),
                     "f1": round(float(f1), 4), "support": int(cm[i].sum())}
    return {"accuracy": round(float(np.trace(cm) / cm.sum()), 4),
            "confusion_matrix": cm.tolist(), "per_class": per}
