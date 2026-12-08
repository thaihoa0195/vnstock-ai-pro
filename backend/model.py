"""Mô hình dự báo xác suất.

Với mỗi khung h phiên:
  * Bộ phân loại Gradient Boosting -> xác suất giá sau h phiên CAO HƠN hiện tại,
    hiệu chỉnh (calibrate) bằng hồi quy logistic trên phần dữ liệu mới nhất
    mà mô hình chưa thấy, để "60%" thực sự nghĩa là ~60% số lần.
  * 3 mô hình hồi quy phân vị -> khoảng giá có thể (10% - 50% - 90%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .features import FEATURES, FEATURE_LABELS

QUANTILES = (0.1, 0.5, 0.9)
CALIB_FRACTION = 0.2


def _clf():
    return HistGradientBoostingClassifier(
        # Cấu hình "thận trọng": cây nông, lá lớn -> tránh học thuộc nhiễu thị trường
        max_iter=200, learning_rate=0.03, max_leaf_nodes=7, max_depth=3,
        min_samples_leaf=1000, l2_regularization=1.0, max_features=0.7, random_state=42,
    )


def _reg(q):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=200, learning_rate=0.04,
        max_leaf_nodes=7, max_depth=3, min_samples_leaf=1000, l2_regularization=1.0,
        random_state=42,
    )


def _dead_cols(X: pd.DataFrame) -> list[str]:
    """Cột hoàn toàn trống (vd. nguồn dữ liệu cơ bản lỗi) -> thay bằng hằng số."""
    return [c for c in FEATURES if X[c].isna().all()]


def _prep(X: pd.DataFrame, dead) -> pd.DataFrame:
    X = X[FEATURES].astype(float)
    if dead:
        X = X.copy()
        X[list(dead)] = 0.0
    return X


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


class CalibratedClassifier:
    """Phân loại + hiệu chỉnh Platt trên đoạn thời gian cuối (có khoảng cách purge)."""

    def __init__(self, horizon: int):
        self.h = horizon
        self.clf = _clf()
        self.platt = None
        self.dead: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray, dates: pd.Series):
        udates = np.sort(dates.unique())
        cut_i = int(len(udates) * (1 - CALIB_FRACTION))
        cut = udates[cut_i]
        purge_end = udates[max(cut_i - self.h, 0)]  # bỏ h phiên để nhãn không chồng lấn
        tr = (dates < purge_end).values
        ca = (dates >= cut).values
        if tr.sum() < 1000 or ca.sum() < 300 or len(np.unique(y[ca])) < 2:
            self.dead = _dead_cols(X)
            self.clf.fit(_prep(X, self.dead), y)
            self.platt = None
            return self
        self.dead = _dead_cols(X[tr])
        self.clf.fit(_prep(X[tr], self.dead), y[tr])
        raw = self.clf.predict_proba(_prep(X[ca], self.dead))[:, 1]
        self.platt = LogisticRegression(C=1.0).fit(_logit(raw), y[ca])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.clf.predict_proba(_prep(X, self.dead))[:, 1]
        if self.platt is None:
            return raw
        return self.platt.predict_proba(_logit(raw))[:, 1]


class Forecaster:
    def __init__(self, horizons):
        self.horizons = list(horizons)
        self.classifiers: dict[int, CalibratedClassifier] = {}
        self.quantiles: dict[int, dict[float, HistGradientBoostingRegressor]] = {}
        self.medians: pd.Series | None = None
        self.dead: list[str] = []
        self.trained_until = None
        self.n_rows = 0

    def fit(self, panel: pd.DataFrame):
        self.medians = panel[FEATURES].median()
        self.dead = _dead_cols(panel)
        for h in self.horizons:
            d = panel.dropna(subset=[f"fwd_{h}"])
            X, r = d[FEATURES], d[f"fwd_{h}"].values
            y = (r > 0).astype(int)
            self.classifiers[h] = CalibratedClassifier(h).fit(X, y, d["date"])
            Xq = _prep(X, self.dead)
            self.quantiles[h] = {q: _reg(q).fit(Xq, r) for q in QUANTILES}
            self.n_rows = max(self.n_rows, len(d))
        self.trained_until = str(pd.Timestamp(panel["date"].max()).date())
        return self

    def predict(self, X: pd.DataFrame) -> dict:
        out = {}
        for h in self.horizons:
            p = float(self.classifiers[h].predict_proba(X)[0])
            qs = sorted(float(self.quantiles[h][q].predict(_prep(X, self.dead))[0]) for q in QUANTILES)
            out[h] = {"prob_up": p, "q10": qs[0], "q50": qs[1], "q90": qs[2]}
        return out

    def predict_batch(self, X: pd.DataFrame) -> pd.DataFrame:
        """Dự báo cho nhiều mã cùng lúc (dùng cho radar toàn thị trường)."""
        out = pd.DataFrame(index=X.index)
        Xp = _prep(X, self.dead)
        for h in self.horizons:
            out[f"p{h}"] = self.classifiers[h].predict_proba(X)
            qs = np.sort(np.vstack([self.quantiles[h][q].predict(Xp) for q in QUANTILES]), axis=0)
            out[f"lo{h}"], out[f"m{h}"], out[f"hi{h}"] = qs[0], qs[1], qs[2]
        return out

    def explain(self, X: pd.DataFrame, horizon: int, top: int = 6) -> list[dict]:
        """Giải thích cục bộ: thay từng đặc trưng bằng giá trị trung vị và xem
        xác suất thay đổi bao nhiêu -> yếu tố nào đang đẩy xác suất lên/xuống."""
        clf = self.classifiers[horizon]
        base = float(clf.predict_proba(X)[0])
        rows = []
        for feat in FEATURES:
            val = X[feat].iloc[0]
            if pd.isna(val) or feat in clf.dead:
                continue
            Xm = X.copy()
            Xm[feat] = self.medians[feat]
            delta = base - float(clf.predict_proba(Xm)[0])
            rows.append({"feature": feat, "label": FEATURE_LABELS.get(feat, feat),
                         "value": float(val), "typical": float(self.medians[feat]),
                         "impact": delta})
        rows.sort(key=lambda r: abs(r["impact"]), reverse=True)
        return [r for r in rows[:top] if abs(r["impact"]) >= 0.002]
