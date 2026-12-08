"""Điều phối: tải dữ liệu, huấn luyện, kiểm thử, dự báo, nhật ký dự báo."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from . import data as D
from .backtest import summarize, walk_forward
from .config import (BACKTEST_PATH, DB_PATH, HORIZONS, INDEX_SYMBOL, MODEL_PATH,
                     RETRAIN_HOURS, UNIVERSE)
from .features import (FEATURES, add_cross_sectional, add_labels, cross_sectional_for,
                       symbol_features)
from .model import Forecaster

log = logging.getLogger(__name__)


class Service:
    def __init__(self):
        self.lock = threading.RLock()
        self.model: Forecaster | None = None
        self.model_time = 0.0
        self.panel: pd.DataFrame | None = None
        self.index_df: pd.DataFrame | None = None
        self.backtest: dict | None = None
        self.status = {"state": "starting", "message": "Đang khởi động…", "error": None}
        self._busy = False
        self._pred_cache: dict = {}
        self._init_db()
        self._load_saved()

    # ------------------------------------------------------------------ #
    # Lưu / nạp
    # ------------------------------------------------------------------ #
    def _load_saved(self):
        try:
            if os.path.exists(MODEL_PATH):
                saved = joblib.load(MODEL_PATH)
                self.model = saved["model"]
                self.model_time = saved["time"]
            if os.path.exists(BACKTEST_PATH):
                with open(BACKTEST_PATH, encoding="utf-8") as fh:
                    self.backtest = json.load(fh)
        except Exception as e:
            log.warning("Không nạp được mô hình đã lưu: %s", e)
            self.model = None

    def _init_db(self):
        with sqlite3.connect(DB_PATH) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS predictions (
                date TEXT, symbol TEXT, horizon INTEGER, close REAL, prob_up REAL,
                q10 REAL, q50 REAL, q90 REAL, created_at TEXT,
                PRIMARY KEY (date, symbol, horizon))""")

    # ------------------------------------------------------------------ #
    # Dữ liệu
    # ------------------------------------------------------------------ #
    def _set(self, state, message, error=None):
        self.status = {"state": state, "message": message, "error": error,
                       "updated": datetime.now().isoformat(timespec="seconds")}
        log.info("[%s] %s", state, message)

    def _symbol_frame(self, sym: str, idx: pd.DataFrame, refresh=False) -> pd.DataFrame:
        px = D.get_prices(sym, refresh=refresh)
        f = symbol_features(px, idx, D.get_foreign(sym), D.get_fundamentals(sym))
        f = add_labels(f, HORIZONS)
        f["symbol"] = sym
        return f.reset_index()

    def build_panel(self, refresh=False) -> pd.DataFrame:
        idx = D.get_prices(INDEX_SYMBOL, refresh=refresh)
        frames, failed = [], []
        for i, sym in enumerate(UNIVERSE):
            self._set("loading", f"Tải dữ liệu {sym} ({i + 1}/{len(UNIVERSE)})…")
            try:
                frames.append(self._symbol_frame(sym, idx, refresh))
            except Exception as e:
                failed.append(sym)
                log.warning("Bỏ qua %s: %s", sym, e)
        if len(frames) < 5:
            raise D.DataError("Không tải được đủ dữ liệu (cần ít nhất 5 mã). "
                              "Nguồn dữ liệu có thể đang chặn hoặc lỗi mạng.")
        panel = pd.concat(frames, ignore_index=True)
        panel = add_cross_sectional(panel)
        # Bỏ giai đoạn đầu chưa đủ dữ liệu tính MA200
        panel = panel[panel["dist_ma200"].notna()].reset_index(drop=True)
        with self.lock:
            self.panel, self.index_df = panel, idx
        if failed:
            log.warning("Không tải được: %s", ", ".join(failed))
        return panel

    # ------------------------------------------------------------------ #
    # Huấn luyện + kiểm thử
    # ------------------------------------------------------------------ #
    def train(self, refresh=True, run_backtest=True):
        if self._busy:
            return
        self._busy = True
        try:
            panel = self.build_panel(refresh=refresh)
            self._set("training", f"Huấn luyện mô hình trên {len(panel):,} dòng dữ liệu…")
            model = Forecaster(HORIZONS).fit(panel)
            joblib.dump({"model": model, "time": time.time()}, MODEL_PATH)
            with self.lock:
                self.model, self.model_time = model, time.time()
                self._pred_cache.clear()
            self._set("ready", "Mô hình sẵn sàng")
            if run_backtest and (self.backtest is None or self._backtest_stale()):
                self.run_backtest(panel)
        except Exception as e:
            log.exception("Huấn luyện lỗi")
            self._set("error" if self.model is None else "ready",
                      "Lỗi khi tải dữ liệu/huấn luyện", str(e))
        finally:
            self._busy = False

    def _backtest_stale(self) -> bool:
        try:
            made = datetime.fromisoformat(self.backtest["created"])
            return (datetime.now() - made).days >= 7
        except Exception:
            return True

    def run_backtest(self, panel: pd.DataFrame):
        results = {}
        for h in HORIZONS:
            self._set("ready", f"Mô hình sẵn sàng · đang kiểm thử walk-forward {h} phiên…")
            res = walk_forward(panel, h, progress=lambda m: self._set("ready", f"Mô hình sẵn sàng · {m}"))
            results[str(h)] = summarize(res, h)
        bt = {"created": datetime.now().isoformat(timespec="seconds"),
              "universe": UNIVERSE, "horizons": results}
        with open(BACKTEST_PATH, "w", encoding="utf-8") as fh:
            json.dump(bt, fh, ensure_ascii=False)
        with self.lock:
            self.backtest = bt
        self._set("ready", "Mô hình sẵn sàng")

    def ensure_fresh(self):
        """Gọi định kỳ: huấn luyện lại ở luồng nền nếu mô hình đã cũ."""
        stale = self.model is None or (time.time() - self.model_time) > RETRAIN_HOURS * 3600
        if stale and not self._busy:
            threading.Thread(target=self.train, daemon=True).start()
        elif self.model is not None and self.panel is None and not self._busy:
            # Có mô hình đã lưu nhưng chưa có dữ liệu trong RAM
            def _load():
                self._busy = True
                try:
                    self.build_panel()
                    self._set("ready", "Mô hình sẵn sàng")
                    if self.backtest is None or self._backtest_stale():
                        self.run_backtest(self.panel)
                except Exception as e:
                    self._set("error", "Lỗi tải dữ liệu", str(e))
                finally:
                    self._busy = False
            threading.Thread(target=_load, daemon=True).start()

    # ------------------------------------------------------------------ #
    # Dự báo
    # ------------------------------------------------------------------ #
    def ready(self) -> bool:
        return self.model is not None and self.panel is not None

    def _latest_row(self, sym: str):
        sym = sym.upper()
        panel = self.panel
        if sym in UNIVERSE and (panel["symbol"] == sym).any():
            rows = panel[panel["symbol"] == sym]
            return rows.iloc[[-1]].copy(), rows
        f = self._symbol_frame(sym, self.index_df)
        f = f[f["dist_ma50"].notna()]
        if f.empty:
            raise D.DataError(f"{sym}: chưa đủ lịch sử giao dịch (cần ~1 năm)")
        last = f.iloc[-1]
        day = panel[panel["date"] == last["date"]]
        if day.empty:
            day = panel[panel["date"] == panel["date"].max()]
        last = cross_sectional_for(last, day)
        return pd.DataFrame([last]), f

    def predict(self, sym: str, explain: bool = True) -> dict:
        sym = sym.upper().strip()
        key = (sym, self.model_time, explain)
        if key in self._pred_cache:
            return self._pred_cache[key]
        with self.lock:
            model = self.model
        X, hist = self._latest_row(sym)
        X[FEATURES] = X[FEATURES].astype(float)
        close = float(X["close"].iloc[0])
        date = str(pd.Timestamp(X["date"].iloc[0]).date())
        preds = model.predict(X)
        horizons = []
        for h in HORIZONS:
            p = preds[h]
            horizons.append({
                "horizon": h, "prob_up": p["prob_up"], "verdict": verdict(p["prob_up"]),
                "ret_q10": p["q10"], "ret_q50": p["q50"], "ret_q90": p["q90"],
                "price_q10": close * (1 + p["q10"]), "price_q50": close * (1 + p["q50"]),
                "price_q90": close * (1 + p["q90"]),
            })
        main_h = 10 if 10 in HORIZONS else HORIZONS[0]
        raw = {k: (None if pd.isna(X[k].iloc[0]) else float(X[k].iloc[0])) for k in FEATURES}
        result = {
            "symbol": sym, "date": date, "close": close,
            "in_universe": sym in UNIVERSE,
            "horizons": horizons,
            "drivers": model.explain(X, main_h) if explain else [],
            "drivers_horizon": main_h,
            "features": raw,
            "data_coverage": {
                "foreign": raw.get("foreign_net_20") is not None,
                "fundamentals": raw.get("pe") is not None or raw.get("pb") is not None,
            },
            "model_trained_until": model.trained_until,
        }
        self._log_prediction(result)
        self._pred_cache[key] = result
        return result

    def scan(self) -> list[dict]:
        out = []
        for sym in UNIVERSE:
            try:
                r = self.predict(sym, explain=False)
                out.append({"symbol": sym, "close": r["close"], "date": r["date"],
                            **{f"p{x['horizon']}": x["prob_up"] for x in r["horizons"]},
                            **{f"m{x['horizon']}": x["ret_q50"] for x in r["horizons"]}})
            except Exception as e:
                log.info("scan %s: %s", sym, e)
        main = 10 if 10 in HORIZONS else HORIZONS[0]
        out.sort(key=lambda r: r.get(f"p{main}", 0), reverse=True)
        return out

    def history(self, sym: str, days: int = 500) -> list[dict]:
        px = D.get_prices(sym.upper())
        px = px.tail(days)
        return [{"time": str(pd.Timestamp(r.date).date()), "open": r.open, "high": r.high,
                 "low": r.low, "close": r.close, "volume": float(r.volume)}
                for r in px.itertuples()]

    def market(self) -> dict:
        idx = D.get_prices(INDEX_SYMBOL)
        last, prev = idx.iloc[-1], idx.iloc[-2]
        breadth = None
        if self.panel is not None:
            day = self.panel[self.panel["date"] == self.panel["date"].max()]
            breadth = float((day["dist_ma50"] > 0).mean())
        return {"date": str(pd.Timestamp(last["date"]).date()), "close": float(last["close"]),
                "change": float(last["close"] / prev["close"] - 1), "breadth_ma50": breadth}

    # ------------------------------------------------------------------ #
    # Nhật ký dự báo – để đối chiếu với kết quả thật sau này
    # ------------------------------------------------------------------ #
    def _log_prediction(self, r: dict):
        try:
            with sqlite3.connect(DB_PATH) as con:
                for x in r["horizons"]:
                    con.execute(
                        "INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?)",
                        (r["date"], r["symbol"], x["horizon"], r["close"], x["prob_up"],
                         x["ret_q10"], x["ret_q50"], x["ret_q90"],
                         datetime.now().isoformat(timespec="seconds")))
        except Exception as e:
            log.warning("Không ghi được nhật ký: %s", e)

    def track_record(self) -> dict:
        with sqlite3.connect(DB_PATH) as con:
            df = pd.read_sql_query("SELECT * FROM predictions", con)
        if df.empty:
            return {"evaluated": 0, "pending": 0, "rows": [], "by_horizon": {}}
        rows, pending = [], 0
        for sym, g in df.groupby("symbol"):
            try:
                px = D.get_prices(sym).set_index("date")["close"]
            except Exception:
                continue
            dates = px.index
            for r in g.itertuples():
                pos = dates.searchsorted(pd.Timestamp(r.date))
                tgt = pos + int(r.horizon)
                if pos >= len(dates) or tgt >= len(dates):
                    pending += 1
                    continue
                actual = float(px.iloc[tgt] / r.close - 1)
                rows.append({"date": r.date, "symbol": sym, "horizon": int(r.horizon),
                             "prob_up": r.prob_up, "actual_return": actual,
                             "hit": bool((r.prob_up >= 0.5) == (actual > 0)),
                             "in_range": bool(r.q10 <= actual <= r.q90)})
        by_h = {}
        for h in HORIZONS:
            sub = [x for x in rows if x["horizon"] == h]
            if sub:
                by_h[str(h)] = {"n": len(sub),
                                "hit_rate": float(np.mean([x["hit"] for x in sub])),
                                "in_range_rate": float(np.mean([x["in_range"] for x in sub]))}
        rows.sort(key=lambda x: x["date"], reverse=True)
        return {"evaluated": len(rows), "pending": pending, "rows": rows[:100], "by_horizon": by_h}

    def status_dict(self) -> dict:
        return {**self.status, "busy": self._busy, "has_model": self.model is not None,
                "has_data": self.panel is not None,
                "trained_until": self.model.trained_until if self.model else None,
                "model_age_hours": round((time.time() - self.model_time) / 3600, 1)
                if self.model else None,
                "universe_size": len(UNIVERSE), "horizons": HORIZONS}


def verdict(p: float) -> dict:
    if p >= 0.62:
        return {"code": "up_strong", "text": "Nghiêng TĂNG rõ"}
    if p >= 0.55:
        return {"code": "up", "text": "Nghiêng tăng nhẹ"}
    if p > 0.45:
        return {"code": "neutral", "text": "Không rõ xu hướng"}
    if p > 0.38:
        return {"code": "down", "text": "Nghiêng giảm nhẹ"}
    return {"code": "down_strong", "text": "Nghiêng GIẢM rõ"}
