"""Kiểm tra lõi ML bằng dữ liệu giả lập (không cần mạng).
1) Bước ngẫu nhiên thuần: mô hình KHÔNG được 'đoán đúng' (AUC ~ 0.5) -> không rò rỉ tương lai.
2) Có tín hiệu ẩn từ khối ngoại: mô hình phải phát hiện được (AUC > 0.5).
Chạy: python -m tests.test_synthetic
"""
import os, sys, tempfile, time
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["UNIVERSE"] = ",".join(f"S{i:02d}" for i in range(20))
os.environ["START_DATE"] = "2016-01-01"
import numpy as np, pandas as pd
from backend import data as D, service as S
from backend.backtest import walk_forward, summarize

def make(signal):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2016-01-01", "2026-12-07")
    n = len(dates)
    idx_r = rng.normal(0.0003, 0.011, n)
    idx = pd.DataFrame({"date": dates, "close": 1000*np.exp(np.cumsum(idx_r))})
    idx["open"]=idx["high"]=idx["low"]=idx["close"]; idx["volume"]=1e8
    px, fr = {}, {}
    for s in os.environ["UNIVERSE"].split(","):
        flow = rng.normal(0, 1, n)
        flow_s = pd.Series(flow).rolling(10, min_periods=1).mean().values
        # lợi nhuận tương lai phụ thuộc vào dòng tiền khối ngoại 10 ngày TRƯỚC đó
        drift = signal * 0.004 * np.roll(flow_s, 1); drift[0] = 0
        r = 0.9*idx_r + rng.normal(0, 0.018, n) + drift
        c = 30*np.exp(np.cumsum(r)); v = rng.lognormal(13, 0.4, n)
        px[s] = pd.DataFrame({"date": dates, "open": c, "high": c*1.01, "low": c*0.99, "close": c, "volume": v})
        fr[s] = pd.DataFrame({"date": dates, "foreign_net_val": flow * (c*1000*v)*0.05})
    D.get_prices = lambda s, refresh=False: idx if s == "VNINDEX" else px[s]
    D.get_foreign = lambda s: fr[s]
    D.get_fundamentals = lambda s: pd.DataFrame(columns=["date","pe","pb","roe"])

for signal, name in ((0.0, "ngẫu nhiên"), (2.0, "có tín hiệu")):
    make(signal)
    svc = S.Service.__new__(S.Service); S.Service.__init__(svc)
    t = time.time()
    panel = svc.build_panel()
    res = walk_forward(panel, 10)
    s = summarize(res, 10)
    print(f"[{name}] rows={len(panel)} AUC={s['auc']:.3f} acc={s['accuracy']:.3f} "
          f"baseline={s['baseline_accuracy']:.3f} momentum={s['momentum_accuracy']:.3f} "
          f"brier_skill={s['brier_skill']:.3f} ({time.time()-t:.0f}s)")
    if signal == 0: assert s["auc"] < 0.54, "Nghi rò rỉ dữ liệu tương lai!"
    else: assert s["auc"] > 0.53, "Mô hình không bắt được tín hiệu"
# Huấn luyện đầy đủ + dự báo + giải thích
svc.train(refresh=False, run_backtest=False)
p = svc.predict("S03"); print({h["horizon"]: round(h["prob_up"],3) for h in p["horizons"]})
print("drivers:", [(d["label"], round(d["impact"],3)) for d in p["drivers"]])
print("scan top:", [(r["symbol"], round(r["p10"],3)) for r in svc.scan()[:3]])
print("track:", svc.track_record()["pending"], "pending")
print("OK")
