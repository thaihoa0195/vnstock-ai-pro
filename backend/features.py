"""Tạo đặc trưng (features) cho mô hình.

Nguyên tắc quan trọng: mọi đặc trưng tại ngày t CHỈ dùng thông tin có trước
hoặc đúng ngày t. Nhãn (lợi nhuận tương lai) được tách riêng.

Nhóm đặc trưng:
  1. Giá & khối lượng của mã (động lượng, biến động, thanh khoản)
  2. Bối cảnh thị trường (VN-Index, độ rộng thị trường, xếp hạng trong rổ)
  3. Dòng tiền khối ngoại
  4. Định giá & hiệu quả kinh doanh (P/E, P/B, ROE)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    # Giá & khối lượng
    "ret_5", "ret_20", "ret_60", "ret_120",
    "vol_20", "vol_60", "vol_ratio_vol",
    "dist_ma20", "dist_ma50", "dist_ma200",
    "rsi_14", "macd_hist", "pos_52w", "drawdown_252",
    "volu_ratio_20", "volu_trend", "turnover_log",
    # Thị trường
    "idx_ret_20", "idx_ret_60", "idx_dist_ma200", "idx_vol_20",
    "rel_ret_20", "rel_ret_60", "beta_60",
    "breadth_ma50", "cs_rank_ret20", "cs_rank_ret60",
    # Khối ngoại
    "foreign_net_5", "foreign_net_20", "foreign_net_60",
    # Cơ bản
    "pe", "pb", "roe", "earn_yield",
]

FEATURE_LABELS = {
    "ret_5": "Biến động giá 1 tuần", "ret_20": "Biến động giá 1 tháng",
    "ret_60": "Biến động giá 3 tháng", "ret_120": "Biến động giá 6 tháng",
    "vol_20": "Độ biến động 1 tháng", "vol_60": "Độ biến động 3 tháng",
    "vol_ratio_vol": "Biến động ngắn/dài hạn",
    "dist_ma20": "Khoảng cách tới MA20", "dist_ma50": "Khoảng cách tới MA50",
    "dist_ma200": "Khoảng cách tới MA200", "rsi_14": "RSI(14)",
    "macd_hist": "MACD histogram", "pos_52w": "Vị trí trong biên 52 tuần",
    "drawdown_252": "Mức giảm từ đỉnh 1 năm",
    "volu_ratio_20": "Khối lượng / TB20", "volu_trend": "Xu hướng thanh khoản",
    "turnover_log": "Quy mô giá trị giao dịch",
    "idx_ret_20": "VN-Index 1 tháng", "idx_ret_60": "VN-Index 3 tháng",
    "idx_dist_ma200": "VN-Index so với MA200", "idx_vol_20": "Biến động VN-Index",
    "rel_ret_20": "Sức mạnh so với VN-Index (1T)",
    "rel_ret_60": "Sức mạnh so với VN-Index (3T)", "beta_60": "Hệ số beta",
    "breadth_ma50": "Độ rộng thị trường (% mã trên MA50)",
    "cs_rank_ret20": "Xếp hạng tăng giá 1T trong VN30",
    "cs_rank_ret60": "Xếp hạng tăng giá 3T trong VN30",
    "foreign_net_5": "Khối ngoại mua ròng 1 tuần",
    "foreign_net_20": "Khối ngoại mua ròng 1 tháng",
    "foreign_net_60": "Khối ngoại mua ròng 3 tháng",
    "pe": "P/E", "pb": "P/B", "roe": "ROE", "earn_yield": "Lợi suất lợi nhuận (1/PE)",
}


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def symbol_features(px: pd.DataFrame, idx: pd.DataFrame,
                    foreign: pd.DataFrame | None = None,
                    fund: pd.DataFrame | None = None) -> pd.DataFrame:
    """Đặc trưng theo từng mã (chưa có đặc trưng so sánh chéo trong rổ)."""
    px = px.sort_values("date").set_index("date")
    c, h, l, v = px["close"], px["high"], px["low"], px["volume"].astype(float)
    f = pd.DataFrame(index=px.index)
    f["close"] = c
    lr = np.log(c).diff()

    for n in (5, 20, 60, 120):
        f[f"ret_{n}"] = c.pct_change(n, fill_method=None)
    f["vol_20"] = lr.rolling(20).std() * np.sqrt(252)
    f["vol_60"] = lr.rolling(60).std() * np.sqrt(252)
    f["vol_ratio_vol"] = f["vol_20"] / f["vol_60"]
    for n in (20, 50, 200):
        f[f"dist_ma{n}"] = c / c.rolling(n).mean() - 1
    f["rsi_14"] = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    hi, lo = h.rolling(252, min_periods=120).max(), l.rolling(252, min_periods=120).min()
    f["pos_52w"] = (c - lo) / (hi - lo).replace(0, np.nan)
    f["drawdown_252"] = c / c.rolling(252, min_periods=120).max() - 1
    vma20 = v.rolling(20).mean()
    f["volu_ratio_20"] = v / vma20.replace(0, np.nan)
    f["volu_trend"] = vma20 / v.rolling(120, min_periods=60).mean().replace(0, np.nan)
    value = c * 1000 * v  # giá trị giao dịch (đồng)
    f["turnover_log"] = np.log1p(value.rolling(20).mean())

    # Bối cảnh thị trường
    ic = idx.set_index("date")["close"].reindex(f.index).ffill()
    ilr = np.log(ic).diff()
    f["idx_ret_20"] = ic.pct_change(20, fill_method=None)
    f["idx_ret_60"] = ic.pct_change(60, fill_method=None)
    f["idx_dist_ma200"] = ic / ic.rolling(200).mean() - 1
    f["idx_vol_20"] = ilr.rolling(20).std() * np.sqrt(252)
    f["rel_ret_20"] = f["ret_20"] - f["idx_ret_20"]
    f["rel_ret_60"] = f["ret_60"] - f["idx_ret_60"]
    f["beta_60"] = lr.rolling(60).cov(ilr) / ilr.rolling(60).var()

    # Khối ngoại (chuẩn hoá theo giá trị giao dịch để so sánh được giữa các mã)
    if foreign is not None and len(foreign):
        net = foreign.set_index("date")["foreign_net_val"].reindex(f.index).fillna(0.0)
        has = foreign["date"].min()
        for n in (5, 20, 60):
            ratio = net.rolling(n).sum() / value.rolling(n).sum().replace(0, np.nan)
            ratio[f.index < has + pd.Timedelta(days=int(n * 1.5))] = np.nan
            f[f"foreign_net_{n}"] = ratio.clip(-1, 1)
    else:
        for n in (5, 20, 60):
            f[f"foreign_net_{n}"] = np.nan

    # Cơ bản – gắn theo ngày công bố ước tính (merge_asof lùi về quá khứ)
    if fund is not None and len(fund):
        fu = fund.sort_values("date")[["date", "pe", "pb", "roe"]]
        m = pd.merge_asof(pd.DataFrame({"date": f.index}), fu, on="date",
                          direction="backward").set_index("date")
        for col in ("pe", "pb", "roe"):
            f[col] = m[col].values
        f["earn_yield"] = np.where(f["pe"] > 0, 1.0 / f["pe"], np.nan)
        f.loc[(f["pe"] <= 0) | (f["pe"] > 200), "pe"] = np.nan
    else:
        for col in ("pe", "pb", "roe", "earn_yield"):
            f[col] = np.nan

    return f.replace([np.inf, -np.inf], np.nan)


def add_cross_sectional(panel: pd.DataFrame) -> pd.DataFrame:
    """Thêm độ rộng thị trường & xếp hạng trong rổ (panel có cột date, symbol)."""
    g = panel.groupby("date")
    panel["breadth_ma50"] = g["dist_ma50"].transform(lambda s: (s > 0).mean())
    panel["cs_rank_ret20"] = g["ret_20"].rank(pct=True)
    panel["cs_rank_ret60"] = g["ret_60"].rank(pct=True)
    return panel


def cross_sectional_for(row: pd.Series, panel_day: pd.DataFrame) -> pd.Series:
    """Tính đặc trưng chéo cho một mã (có thể ngoài rổ) so với rổ tại cùng ngày."""
    row = row.copy()
    row["breadth_ma50"] = float((panel_day["dist_ma50"] > 0).mean()) if len(panel_day) else np.nan
    for src, dst in (("ret_20", "cs_rank_ret20"), ("ret_60", "cs_rank_ret60")):
        vals = panel_day[src].dropna()
        row[dst] = float((vals < row[src]).mean()) if len(vals) and pd.notna(row[src]) else np.nan
    return row


def add_labels(df: pd.DataFrame, horizons) -> pd.DataFrame:
    """Lợi nhuận tương lai sau h phiên (chỉ dùng làm nhãn, KHÔNG làm đặc trưng)."""
    for h in horizons:
        df[f"fwd_{h}"] = df["close"].shift(-h) / df["close"] - 1
    return df
