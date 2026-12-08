"""Kiểm thử walk-forward: mô phỏng đúng cách mô hình được dùng ngoài đời.

Mỗi vòng: huấn luyện trên dữ liệu QUÁ KHỨ -> dự báo giai đoạn TIẾP THEO mà mô
hình chưa từng thấy -> trượt cửa sổ lên. Giữa tập huấn luyện và tập kiểm tra
có khoảng cách h phiên (purge) để nhãn tương lai không rò rỉ sang.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .config import WF_MIN_TRAIN_DAYS, WF_STEP_DAYS, TOP_K, COST_ROUNDTRIP
from .features import FEATURES
from .model import CalibratedClassifier

log = logging.getLogger(__name__)


def walk_forward(panel: pd.DataFrame, h: int, progress=None) -> pd.DataFrame:
    d = panel.dropna(subset=[f"fwd_{h}"]).sort_values("date")
    udates = np.sort(d["date"].unique())
    starts = list(range(WF_MIN_TRAIN_DAYS, len(udates), WF_STEP_DAYS))
    out = []
    for k, si in enumerate(starts):
        test_start = udates[si]
        test_end = udates[min(si + WF_STEP_DAYS, len(udates)) - 1]
        train_end = udates[max(si - h, 0)]
        tr = d[d["date"] < train_end]
        te = d[(d["date"] >= test_start) & (d["date"] <= test_end)]
        if len(tr) < 2000 or te.empty:
            continue
        y = (tr[f"fwd_{h}"] > 0).astype(int).values
        model = CalibratedClassifier(h).fit(tr[FEATURES], y, tr["date"])
        te = te[["date", "symbol", "ret_20", f"fwd_{h}"]].copy()
        te["prob"] = model.predict_proba(d.loc[te.index, FEATURES])
        te["train_base_rate"] = y.mean()
        out.append(te)
        if progress:
            progress(f"Kiểm thử {h} phiên: vòng {k + 1}/{len(starts)}")
    if not out:
        return pd.DataFrame()
    res = pd.concat(out).rename(columns={f"fwd_{h}": "fwd"})
    res["y"] = (res["fwd"] > 0).astype(int)
    return res


def summarize(res: pd.DataFrame, h: int) -> dict:
    if res.empty:
        return {"horizon": h, "ok": False}
    y, p = res["y"].values, res["prob"].values
    base = float(y.mean())
    acc = float(((p >= 0.5).astype(int) == y).mean())
    momentum_acc = float(((res["ret_20"] > 0).astype(int) == y).mean())
    brier = float(brier_score_loss(y, p))
    brier_ref = float(brier_score_loss(y, res["train_base_rate"].values))
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")

    # Bảng hiệu chỉnh: mô hình nói X% thì thực tế tăng bao nhiêu %?
    bins = [0, 0.35, 0.45, 0.5, 0.55, 0.65, 1.0]
    res = res.assign(bin=pd.cut(res["prob"], bins, include_lowest=True))
    calib = []
    for b, g in res.groupby("bin", observed=True):
        calib.append({"bin": f"{max(b.left, 0) * 100:.0f}–{b.right * 100:.0f}%",
                      "predicted": float(g["prob"].mean()),
                      "actual": float(g["y"].mean()), "n": int(len(g)),
                      "avg_return": float(g["fwd"].mean())})

    # Độ chính xác khi mô hình "tự tin"
    conf_up = res[res["prob"] >= 0.6]
    conf_dn = res[res["prob"] <= 0.4]

    # Chiến lược minh hoạ: mỗi h phiên mua TOP_K mã có xác suất cao nhất
    dates = np.sort(res["date"].unique())[::h]
    eq_s, eq_b, curve = 1.0, 1.0, []
    for dt in dates:
        g = res[res["date"] == dt]
        if len(g) < TOP_K:
            continue
        pick = g.nlargest(TOP_K, "prob")["fwd"].mean() - COST_ROUNDTRIP
        bench = g["fwd"].mean()
        eq_s *= 1 + pick
        eq_b *= 1 + bench
        curve.append({"date": str(pd.Timestamp(dt).date()),
                      "model": round(eq_s, 4), "bench": round(eq_b, 4)})
    years = max(len(curve) * h / 252, 1e-9)

    return {
        "horizon": h, "ok": True,
        "period": [str(pd.Timestamp(res["date"].min()).date()),
                   str(pd.Timestamp(res["date"].max()).date())],
        "n_predictions": int(len(res)),
        "base_rate": base,
        "accuracy": acc,
        "baseline_accuracy": max(base, 1 - base),
        "momentum_accuracy": momentum_acc,
        "auc": auc,
        "brier": brier,
        "brier_skill": 1 - brier / brier_ref if brier_ref > 0 else 0.0,
        "confident_up": {"n": int(len(conf_up)),
                         "hit_rate": float(conf_up["y"].mean()) if len(conf_up) else None,
                         "avg_return": float(conf_up["fwd"].mean()) if len(conf_up) else None},
        "confident_down": {"n": int(len(conf_dn)),
                           "hit_rate": float(1 - conf_dn["y"].mean()) if len(conf_dn) else None,
                           "avg_return": float(conf_dn["fwd"].mean()) if len(conf_dn) else None},
        "avg_return_all": float(res["fwd"].mean()),
        "calibration": calib,
        "strategy": {
            "curve": curve,
            "cagr_model": float(eq_s ** (1 / years) - 1) if curve else None,
            "cagr_bench": float(eq_b ** (1 / years) - 1) if curve else None,
        },
    }
