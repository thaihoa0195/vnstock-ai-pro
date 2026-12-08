"""Điều phối: quét toàn thị trường, huấn luyện, kiểm thử, dự báo, nhật ký dự báo."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd

from . import data as D
from .backtest import summarize, walk_forward
from .config import (BACKTEST_PATH, DB_PATH, HORIZONS, INDEX_SYMBOL, MIN_ROWS, MODEL_PATH,
                     PRICE_LIMIT, RETRAIN_HOURS, SCAN_HISTORY_DAYS, SCAN_WORKERS,
                     TRAIN_START, TRAIN_TOP_N, UNIVERSE)
from .features import (FEATURES, add_cross_sectional, add_labels, cross_sectional_for,
                       symbol_features)
from .model import Forecaster

log = logging.getLogger(__name__)

TOP_MIN_LIQ = 5e9      # Top 5 đề xuất: chỉ xét mã giao dịch TB >= 5 tỷ đồng/phiên
SCAN_MIN_LIQ = 1e9     # Radar mặc định ẩn mã giao dịch < 1 tỷ đồng/phiên


class Service:
    def __init__(self):
        self.lock = threading.RLock()
        self.model: Forecaster | None = None
        self.model_time = 0.0
        self.panel: pd.DataFrame | None = None       # dữ liệu huấn luyện (top thanh khoản)
        self.index_df: pd.DataFrame | None = None
        self.scan_df: pd.DataFrame | None = None     # dự báo cho toàn thị trường
        self.scan_time: str | None = None
        self.backtest: dict | None = None
        self.status = {"state": "starting", "message": "Đang khởi động…", "error": None}
        self._busy = False
        self._pred_cache: dict = {}
        self.symbols = {s["symbol"]: s for s in D.load_symbols()}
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

    def _set(self, state, message, error=None):
        self.status = {"state": state, "message": message, "error": error,
                       "updated": datetime.now().isoformat(timespec="seconds")}
        log.info("[%s] %s", state, message)

    # ------------------------------------------------------------------ #
    # Dữ liệu
    # ------------------------------------------------------------------ #
    def _limit(self, sym: str):
        ex = self.symbols.get(sym, {}).get("exchange")
        return PRICE_LIMIT.get(ex, 0.15)

    def _frame(self, sym: str, idx: pd.DataFrame, full: bool, foreign: bool,
               refresh=False) -> pd.DataFrame:
        start = None if full else (datetime.now() - timedelta(days=SCAN_HISTORY_DAYS)).strftime("%Y-%m-%d")
        px = D.get_prices(sym, refresh=refresh, start=start, limit=self._limit(sym))
        if full:
            px = px[px["date"] >= pd.Timestamp(TRAIN_START) - pd.Timedelta(days=400)]
        if len(px) < MIN_ROWS:
            raise D.DataError(f"{sym}: chưa đủ lịch sử giao dịch")
        f = symbol_features(px, idx, D.get_foreign(sym) if foreign else None,
                            D.get_fundamentals(sym) if full else None)
        f = add_labels(f, HORIZONS)
        cols = [c for c in FEATURES if c in f.columns]
        f[cols] = f[cols].astype("float32")
        f["symbol"] = sym
        f["liq"] = float((px["close"] * 1000 * px["volume"]).tail(20).mean())
        return f.reset_index()

    def scan_market(self, idx: pd.DataFrame, refresh=False) -> pd.DataFrame:
        """Đặc trưng phiên mới nhất của toàn bộ ~1.500 mã (tải song song)."""
        syms = list(self.symbols)
        last_idx = idx["date"].max()
        rows, done = [], 0

        def work(sym):
            f = self._frame(sym, idx, full=False, foreign=False, refresh=refresh)
            last = f.iloc[-1]
            if last["date"] < last_idx - pd.Timedelta(days=14):  # đã ngừng giao dịch
                return None
            return last

        with ThreadPoolExecutor(SCAN_WORKERS) as ex:
            futs = {ex.submit(work, s): s for s in syms}
            for fut in as_completed(futs):
                done += 1
                if done % 50 == 0:
                    self._set(self.status["state"] if self.model else "loading",
                              f"Quét toàn thị trường: {done}/{len(syms)} mã…")
                try:
                    r = fut.result()
                    if r is not None:
                        rows.append(r)
                except Exception as e:
                    log.debug("scan %s: %s", futs[fut], e)
        snap = pd.DataFrame(rows).reset_index(drop=True)
        log.info("Quét xong %d/%d mã có dữ liệu", len(snap), len(syms))
        return snap

    def build_panel(self, train_syms: list[str], idx: pd.DataFrame, refresh=False) -> pd.DataFrame:
        frames, done = [], 0
        with ThreadPoolExecutor(4) as ex:
            futs = {ex.submit(self._frame, s, idx, True, True, refresh): s for s in train_syms}
            for fut in as_completed(futs):
                done += 1
                if done % 10 == 0:
                    self._set(self.status["state"] if self.model else "loading",
                              f"Tải dữ liệu huấn luyện: {done}/{len(train_syms)} mã…")
                try:
                    frames.append(fut.result())
                except Exception as e:
                    log.warning("Bỏ qua %s: %s", futs[fut], e)
        if len(frames) < 5:
            raise D.DataError("Không tải được đủ dữ liệu (cần ít nhất 5 mã). "
                              "Nguồn dữ liệu có thể đang chặn hoặc lỗi mạng.")
        panel = pd.concat(frames, ignore_index=True)
        del frames
        panel = panel[panel["date"] >= pd.Timestamp(TRAIN_START)]
        panel = add_cross_sectional(panel)
        panel = panel[panel["dist_ma200"].notna()].reset_index(drop=True)
        for c in ("breadth_ma50", "cs_rank_ret20", "cs_rank_ret60"):
            panel[c] = panel[c].astype("float32")
        return panel

    def _choose_train(self, snap: pd.DataFrame) -> list[str]:
        top = snap.sort_values("liq", ascending=False)["symbol"].head(TRAIN_TOP_N).tolist()
        have = set(snap["symbol"])
        return list(dict.fromkeys([s for s in UNIVERSE if s in have] + top))

    # ------------------------------------------------------------------ #
    # Huấn luyện + kiểm thử + radar
    # ------------------------------------------------------------------ #
    def _refresh_all(self, retrain: bool, refresh: bool):
        idx = D.get_prices(INDEX_SYMBOL, refresh=refresh)
        state = "ready" if self.model else "loading"
        self._set(state, f"Quét toàn thị trường ({len(self.symbols)} mã)…")
        snap = self.scan_market(idx, refresh=refresh)
        train_syms = self._choose_train(snap)
        panel = self.build_panel(train_syms, idx, refresh=refresh)
        with self.lock:
            self.panel, self.index_df = panel, idx
        if retrain or self.model is None:
            self._set("training" if self.model is None else "ready",
                      f"Huấn luyện mô hình trên {len(panel):,} dòng ({panel['symbol'].nunique()} mã)…")
            model = Forecaster(HORIZONS).fit(panel)
            joblib.dump({"model": model, "time": time.time()}, MODEL_PATH)
            with self.lock:
                self.model, self.model_time = model, time.time()
                self._pred_cache.clear()
        self._set("ready", "Tính dự báo cho toàn thị trường…")
        self._compute_scan(snap)
        self._log_top_picks()
        self._set("ready", "Mô hình sẵn sàng")

    def _compute_scan(self, snap: pd.DataFrame):
        panel, model = self.panel, self.model
        last_rows = panel.sort_values("date").groupby("symbol").tail(1).set_index("symbol")
        ref_day = panel[panel["date"] == panel["date"].max()]
        rows = []
        for _, r in snap.iterrows():
            sym = r["symbol"]
            if sym in last_rows.index and last_rows.loc[sym, "date"] >= r["date"]:
                row = last_rows.loc[sym].copy()
                row["symbol"] = sym
                row["liq"] = r["liq"]
            else:
                row = cross_sectional_for(r, ref_day)
            rows.append(row)
        X = pd.DataFrame(rows).reset_index(drop=True)
        X[FEATURES] = X[FEATURES].astype(float)
        pred = model.predict_batch(X)
        out = pd.concat([X[["symbol", "date", "close", "liq", "foreign_net_20"]], pred], axis=1)
        out["name"] = out["symbol"].map(lambda s: self.symbols.get(s, {}).get("name", ""))
        out["sector"] = out["symbol"].map(lambda s: self.symbols.get(s, {}).get("sector", ""))
        out["exchange"] = out["symbol"].map(lambda s: self.symbols.get(s, {}).get("exchange", ""))
        out["date"] = out["date"].map(lambda d: str(pd.Timestamp(d).date()))
        with self.lock:
            self.scan_df = out
            self.scan_time = datetime.now().isoformat(timespec="minutes")

    def train(self, refresh=True, run_backtest=True, retrain=True):
        if self._busy:
            return
        self._busy = True
        try:
            self._refresh_all(retrain=retrain, refresh=refresh)
            if run_backtest and (self.backtest is None or self._backtest_stale()):
                self.run_backtest(self.panel)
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
              "universe": sorted(panel["symbol"].unique().tolist()), "horizons": results}
        with open(BACKTEST_PATH, "w", encoding="utf-8") as fh:
            json.dump(bt, fh, ensure_ascii=False)
        with self.lock:
            self.backtest = bt
        self._set("ready", "Mô hình sẵn sàng")

    def ensure_fresh(self):
        """Gọi định kỳ: cập nhật ở luồng nền nếu mô hình/dữ liệu đã cũ."""
        if self._busy:
            return
        stale = self.model is None or (time.time() - self.model_time) > RETRAIN_HOURS * 3600
        if stale:
            threading.Thread(target=self.train, daemon=True).start()
        elif self.panel is None or self.scan_df is None:
            threading.Thread(target=self.train, kwargs={"refresh": False, "retrain": False},
                             daemon=True).start()

    # ------------------------------------------------------------------ #
    # Dự báo
    # ------------------------------------------------------------------ #
    def ready(self) -> bool:
        return self.model is not None and self.panel is not None

    def _latest_row(self, sym: str):
        panel = self.panel
        rows = panel[panel["symbol"] == sym]
        if len(rows):
            return rows.iloc[[-1]].copy(), True
        f = self._frame(sym, self.index_df, full=False, foreign=True)
        f = f[f["dist_ma50"].notna()]
        if f.empty:
            raise D.DataError(f"{sym}: chưa đủ lịch sử giao dịch (cần ~1 năm)")
        last = f.iloc[-1]
        day = panel[panel["date"] == last["date"]]
        if day.empty:
            day = panel[panel["date"] == panel["date"].max()]
        return pd.DataFrame([cross_sectional_for(last, day)]), False

    def predict(self, sym: str, explain: bool = True) -> dict:
        sym = sym.upper().strip()
        key = (sym, self.model_time, explain)
        if key in self._pred_cache:
            return self._pred_cache[key]
        with self.lock:
            model = self.model
        X, in_train = self._latest_row(sym)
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
        meta = self.symbols.get(sym, {})
        result = {
            "symbol": sym, "date": date, "close": close,
            "name": meta.get("name", ""), "sector": meta.get("sector", ""),
            "exchange": meta.get("exchange", ""),
            "in_universe": in_train,
            "liq": float(X["liq"].iloc[0]) if "liq" in X else None,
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

    def scan(self, exchange: str = "", min_liq: float = SCAN_MIN_LIQ, q: str = "",
             sort: str = "p10", limit: int = 200) -> dict:
        df = self.scan_df
        if df is None:
            return {"rows": [], "total": 0, "scanned": 0, "updated": None}
        d = df
        if exchange:
            d = d[d["exchange"] == exchange.upper()]
        if min_liq:
            d = d[d["liq"] >= min_liq]
        if q:
            qq = q.upper()
            d = d[d["symbol"].str.contains(qq) | d["name"].str.upper().str.contains(qq, regex=False)]
        if sort not in d.columns:
            sort = "p10"
        d = d.sort_values(sort, ascending=False)
        rows = json.loads(d.head(limit).to_json(orient="records", force_ascii=False))
        return {"rows": rows, "total": int(len(d)), "scanned": int(len(df)),
                "updated": self.scan_time}

    def top_picks(self, n: int = 5) -> dict:
        df = self.scan_df
        if df is None:
            return {}
        liquid = df[df["liq"] >= TOP_MIN_LIQ]
        out = {}
        for h in HORIZONS:
            d = liquid.sort_values(f"p{h}", ascending=False).head(n)
            out[str(h)] = [{
                "symbol": r.symbol, "name": r.name, "sector": r.sector, "exchange": r.exchange,
                "close": float(r.close), "liq": float(r.liq), "prob_up": float(getattr(r, f"p{h}")),
                "ret_q10": float(getattr(r, f"lo{h}")), "ret_q50": float(getattr(r, f"m{h}")),
                "ret_q90": float(getattr(r, f"hi{h}")),
                "verdict": verdict(float(getattr(r, f"p{h}"))),
            } for r in d.itertuples()]
        return {"picks": out, "min_liq": TOP_MIN_LIQ, "pool": int(len(liquid)),
                "updated": self.scan_time}

    def history(self, sym: str, days: int = 500) -> list[dict]:
        sym = sym.upper()
        start = (datetime.now() - timedelta(days=int(days * 1.5) + 30)).strftime("%Y-%m-%d")
        px = D.get_prices(sym, start=start, limit=self._limit(sym)).tail(days)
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

    def symbol_list(self) -> list[dict]:
        return [{"s": s, "n": m.get("name", ""), "e": m.get("exchange", "")}
                for s, m in sorted(self.symbols.items())]

    # ------------------------------------------------------------------ #
    # Nhật ký dự báo – để đối chiếu với kết quả thật sau này
    # ------------------------------------------------------------------ #
    def _log_rows(self, rows):
        try:
            with sqlite3.connect(DB_PATH) as con:
                con.executemany("INSERT OR IGNORE INTO predictions VALUES (?,?,?,?,?,?,?,?,?)", rows)
        except Exception as e:
            log.warning("Không ghi được nhật ký: %s", e)

    def _log_prediction(self, r: dict):
        now = datetime.now().isoformat(timespec="seconds")
        self._log_rows([(r["date"], r["symbol"], x["horizon"], r["close"], x["prob_up"],
                         x["ret_q10"], x["ret_q50"], x["ret_q90"], now) for x in r["horizons"]])

    def _log_top_picks(self):
        """Ghi lại Top 5 mỗi ngày để sau này chấm điểm công khai."""
        tp = self.top_picks().get("picks", {})
        df = self.scan_df.set_index("symbol")
        now = datetime.now().isoformat(timespec="seconds")
        rows = []
        for h, picks in tp.items():
            for p in picks:
                rows.append((df.loc[p["symbol"], "date"], p["symbol"], int(h), p["close"],
                             p["prob_up"], p["ret_q10"], p["ret_q50"], p["ret_q90"], now))
        self._log_rows(rows)

    def track_record(self) -> dict:
        with sqlite3.connect(DB_PATH) as con:
            df = pd.read_sql_query("SELECT * FROM predictions", con)
        if df.empty:
            return {"evaluated": 0, "pending": 0, "rows": [], "by_horizon": {}}
        rows, pending = [], 0
        start = (datetime.now() - timedelta(days=SCAN_HISTORY_DAYS)).strftime("%Y-%m-%d")
        for sym, g in df.groupby("symbol"):
            try:
                px = D.get_prices(sym, start=start, limit=self._limit(sym)).set_index("date")["close"]
            except Exception:
                continue
            dates = px.index
            for r in g.itertuples():
                pos = dates.searchsorted(pd.Timestamp(r.date))
                tgt = pos + int(r.horizon)
                if pos >= len(dates) or tgt >= len(dates):
                    pending += 1
                    continue
                actual = float(px.iloc[tgt] / px.iloc[pos] - 1)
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
                "has_data": self.panel is not None and self.scan_df is not None,
                "trained_until": self.model.trained_until if self.model else None,
                "model_age_hours": round((time.time() - self.model_time) / 3600, 1)
                if self.model else None,
                "universe_size": len(self.symbols),
                "train_size": int(self.panel["symbol"].nunique()) if self.panel is not None else None,
                "scanned": int(len(self.scan_df)) if self.scan_df is not None else None,
                "horizons": HORIZONS}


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
