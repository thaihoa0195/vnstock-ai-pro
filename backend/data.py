"""Lấy dữ liệu thị trường Việt Nam.

Nguồn (thử lần lượt, cái nào được dùng cái đó):
  * Giá/khối lượng: API Entrade (DNSE) -> vnstock -> API dchart của VNDirect
  * Giao dịch khối ngoại: CafeF (~1 năm gần nhất) -> API finfo của VNDirect
  * Chỉ số cơ bản (P/E, P/B, ROE theo quý): vnstock

Dữ liệu được lưu đệm thành CSV trong data/cache để không gọi API liên tục.
Giá cổ phiếu dùng đơn vị nghìn đồng (65.3 = 65.300 đ).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

import json

from .config import (CACHE_DIR, START_DATE, PRICE_CACHE_HOURS, SLOW_CACHE_HOURS,
                     SYMBOLS_FILE, SYMBOLS_URL, UNIVERSE)

log = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}


class DataError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Tiện ích
# --------------------------------------------------------------------------- #
_vn_lock = threading.Lock()
_vn_last_call = [0.0]
VNSTOCK_MIN_INTERVAL = 3.2  # vnstock bản miễn phí giới hạn ~20 lượt/phút


def _throttle_vnstock():
    with _vn_lock:
        wait = VNSTOCK_MIN_INTERVAL - (time.time() - _vn_last_call[0])
        if wait > 0:
            time.sleep(wait)
        _vn_last_call[0] = time.time()


def _cache_file(kind: str, symbol: str) -> str:
    return os.path.join(CACHE_DIR, f"{kind}_{symbol.upper()}.csv")


def _read_cache(path: str, max_age_hours: float | None):
    if not os.path.exists(path):
        return None
    if max_age_hours is not None and time.time() - os.path.getmtime(path) > max_age_hours * 3600:
        return None
    try:
        return pd.read_csv(path, parse_dates=["date"])
    except Exception:  # file hỏng
        return None


def _normalize_ohlcv(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" not in df.columns:
        for cand in ("time", "tradingdate", "trading_date"):
            if cand in df.columns:
                df = df.rename(columns={cand: "date"})
                break
    need = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise DataError(f"Thiếu cột {missing}")
    df = df[need]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    for c in need[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = (df.dropna(subset=["close"]).drop_duplicates("date", keep="last")
            .sort_values("date").reset_index(drop=True))
    df = df[df["close"] > 0]
    # Chuẩn hoá về nghìn đồng cho cổ phiếu (một số nguồn trả về đồng)
    if symbol.upper() != "VNINDEX" and len(df) and df["close"].median() > 1000:
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] / 1000.0
    if len(df) < 30:
        raise DataError("Quá ít dữ liệu")
    return df


# --------------------------------------------------------------------------- #
# Giá
# --------------------------------------------------------------------------- #
def _prices_vnstock(symbol: str, start: str, end: str, source: str) -> pd.DataFrame:
    from vnstock import Vnstock  # import chậm, chỉ khi cần
    _throttle_vnstock()
    stock = Vnstock().stock(symbol=symbol, source=source)
    df = stock.quote.history(start=start, end=end, interval="1D")
    return _normalize_ohlcv(df, symbol)


def _prices_entrade(symbol: str, start: str, end: str) -> pd.DataFrame:
    """API biểu đồ của DNSE/Entrade – nhanh, chạy được từ máy chủ nước ngoài."""
    is_idx = symbol.upper() in ("VNINDEX", "VN30", "HNX", "HNXINDEX", "UPCOM")
    t0 = int(pd.Timestamp(start).timestamp())
    t1 = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp())
    r = requests.get(
        f"https://services.entrade.com.vn/chart-api/v2/ohlcs/{'index' if is_idx else 'stock'}",
        params={"from": t0, "to": t1, "symbol": symbol, "resolution": "1D"},
        headers=HEADERS, timeout=25,
    )
    r.raise_for_status()
    j = r.json()
    if not j.get("t"):
        raise DataError(f"Entrade: không có dữ liệu cho {symbol}")
    dates = (pd.to_datetime(j["t"], unit="s", utc=True)
               .tz_convert("Asia/Ho_Chi_Minh").tz_localize(None).normalize())
    df = pd.DataFrame({"date": dates, "open": j["o"], "high": j["h"],
                       "low": j["l"], "close": j["c"], "volume": j["v"]})
    return _normalize_ohlcv(df, symbol)


def _prices_vnstock4(symbol: str, start: str, end: str) -> pd.DataFrame:
    """vnstock bản 4.x (API Market)."""
    from vnstock import Market
    _throttle_vnstock()
    m = Market()
    if symbol.upper() in ("VNINDEX", "VN30", "HNXINDEX", "UPCOM"):
        df = m.index(symbol).ohlcv(start=start, end=end)
    else:
        df = m.equity(symbol).ohlcv(start=start, end=end)
    return _normalize_ohlcv(df, symbol)


def _prices_vndirect(symbol: str, start: str, end: str) -> pd.DataFrame:
    t0 = int(pd.Timestamp(start).timestamp())
    t1 = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp())
    r = requests.get(
        "https://dchart-api.vndirect.com.vn/dchart/history",
        params={"resolution": "D", "symbol": symbol, "from": t0, "to": t1},
        headers=HEADERS, timeout=8,
    )
    r.raise_for_status()
    j = r.json()
    if j.get("s") != "ok" or not j.get("t"):
        raise DataError(f"VNDirect: không có dữ liệu cho {symbol}")
    dates = (pd.to_datetime(j["t"], unit="s", utc=True)
               .tz_convert("Asia/Ho_Chi_Minh").tz_localize(None).normalize())
    df = pd.DataFrame({"date": dates, "open": j["o"], "high": j["h"],
                       "low": j["l"], "close": j["c"], "volume": j["v"]})
    return _normalize_ohlcv(df, symbol)


def get_prices(symbol: str, refresh: bool = False, start: str | None = None,
               limit: float | None = None) -> pd.DataFrame:
    """Giá ngày. start=None -> toàn bộ lịch sử từ START_DATE; start=ngày -> lịch sử ngắn
    (dùng khi quét cả thị trường). limit = biên độ sàn để điều chỉnh chia tách/cổ tức."""
    symbol = symbol.upper().strip()
    short = start is not None
    path = _cache_file("pxs" if short else "px", symbol)
    if not refresh:
        cached = _read_cache(path, PRICE_CACHE_HOURS)
        if cached is None and short:  # dùng bản đầy đủ nếu đã có
            cached = _read_cache(_cache_file("px", symbol), PRICE_CACHE_HOURS)
        if cached is not None:
            return adjust_corporate_actions(cached, limit)
    start = start or START_DATE
    end = datetime.now().strftime("%Y-%m-%d")
    errors = []
    attempts = [
        ("entrade", lambda: _prices_entrade(symbol, start, end)),
        ("vnstock4", lambda: _prices_vnstock4(symbol, start, end)),
        ("vnstock-VCI", lambda: _prices_vnstock(symbol, start, end, "VCI")),
    ]
    if not short:  # VNDirect chậm/bị chặn từ máy chủ nước ngoài: chỉ thử khi cần đủ lịch sử
        attempts.append(("vndirect", lambda: _prices_vndirect(symbol, start, end)))
    for name, fn in attempts:
        try:
            df = fn()
            df.to_csv(path, index=False)
            log.debug("Giá %s: %d phiên từ %s", symbol, len(df), name)
            return adjust_corporate_actions(df, limit)
        except Exception as e:  # thử nguồn tiếp theo
            errors.append(f"{name}: {e}")
    stale = _read_cache(path, None)
    if stale is not None:
        log.warning("Dùng dữ liệu cũ cho %s (%s)", symbol, "; ".join(errors))
        return adjust_corporate_actions(stale, limit)
    raise DataError(f"Không lấy được giá {symbol}: " + " | ".join(errors))


def adjust_corporate_actions(df: pd.DataFrame, limit: float | None) -> pd.DataFrame:
    """Nguồn giá trả về giá CHƯA điều chỉnh. Ngày chia cổ tức bằng cổ phiếu / tách cổ
    phiếu làm giá "rơi" vượt biên độ sàn – không phải biến động thật. Phát hiện các
    bước nhảy vượt biên độ và điều chỉnh lùi toàn bộ giá trước đó."""
    if limit is None or len(df) < 2:
        return df
    df = df.sort_values("date").reset_index(drop=True)
    c = df["close"].to_numpy(dtype=float)
    ratio = c[1:] / c[:-1]
    gap_days = df["date"].diff().dt.days.to_numpy()[1:]
    jumps = np.where(((ratio < 1 - limit - 0.01) | (ratio > 1 + limit + 0.01)) & (gap_days < 20))[0]
    if len(jumps) == 0:
        return df
    df = df.copy()
    factor = np.ones(len(df))
    for j in jumps:  # j: chỉ số phiên trước bước nhảy
        factor[: j + 1] *= ratio[j]
    for col in ("open", "high", "low", "close"):
        df[col] = df[col] * factor
    df["volume"] = df["volume"] / factor
    return df


# --------------------------------------------------------------------------- #
# Danh sách mã toàn thị trường
# --------------------------------------------------------------------------- #
_symbols_cache: list[dict] | None = None


def load_symbols() -> list[dict]:
    """~1.520 mã cổ phiếu (mã, tên, ngành, sàn). Không có file thì tải từ GitHub."""
    global _symbols_cache
    if _symbols_cache is not None:
        return _symbols_cache
    data = None
    for path in (SYMBOLS_FILE, os.path.join(CACHE_DIR, "all_symbols.json")):
        if os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
                break
            except Exception:
                pass
    if data is None:
        try:
            r = requests.get(SYMBOLS_URL, headers=HEADERS, timeout=20)
            r.raise_for_status()
            data = r.json()
            with open(os.path.join(CACHE_DIR, "all_symbols.json"), "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False)
        except Exception as e:
            log.warning("Không tải được danh sách mã: %s – chỉ dùng VN30", e)
            data = [{"symbol": s, "exchange": "HOSE", "name": s, "sector": ""} for s in UNIVERSE]
    _symbols_cache = [s for s in data
                      if not s.get("is_index") and len(str(s.get("symbol", ""))) == 3]
    return _symbols_cache


# --------------------------------------------------------------------------- #
# Khối ngoại
# --------------------------------------------------------------------------- #
def _foreign_cafef(symbol: str) -> pd.DataFrame:
    """Lịch sử mua/bán của khối ngoại từ CafeF (chỉ có ~250 phiên gần nhất)."""
    rows, end = [], datetime.now().strftime("%m/%d/%Y")
    for page in range(1, 16):
        r = requests.get(
            "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/GDKhoiNgoai.ashx",
            params={"Symbol": symbol, "StartDate": "01/01/2015", "EndDate": end,
                    "PageIndex": page, "PageSize": 30},
            headers=HEADERS, timeout=10,
        )
        r.raise_for_status()
        data = (r.json().get("Data") or {}).get("Data") or []
        rows += [d for d in data if str(d.get("Symbol", symbol)).upper() == symbol]
        if len(data) < 30:
            break
    if not rows:
        raise DataError("CafeF: không có dữ liệu khối ngoại")
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["Ngay"], format="%d/%m/%Y", errors="coerce"),
        "foreign_net_val": pd.to_numeric(df["GtMua"], errors="coerce")
                           - pd.to_numeric(df["GtBan"], errors="coerce"),
    })
    return out.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)


def _foreign_vndirect(symbol: str) -> pd.DataFrame:
    r = requests.get(
        "https://finfo-api.vndirect.com.vn/v4/foreigns",
        params={"q": f"code:{symbol}~tradingDate:gte:{START_DATE}",
                "sort": "tradingDate", "size": 5000, "page": 1},
        headers=HEADERS, timeout=6,
    )
    r.raise_for_status()
    rows = r.json().get("data", [])
    if not rows:
        raise DataError("không có dữ liệu khối ngoại")
    df = pd.DataFrame(rows)
    cols = {c.lower(): c for c in df.columns}
    dcol = cols.get("tradingdate") or cols.get("date")
    if "netval" in cols:
        net = pd.to_numeric(df[cols["netval"]], errors="coerce")
    elif "buyval" in cols and "sellval" in cols:
        net = (pd.to_numeric(df[cols["buyval"]], errors="coerce")
               - pd.to_numeric(df[cols["sellval"]], errors="coerce"))
    else:
        raise DataError("thiếu cột giá trị mua/bán ròng")
    out = pd.DataFrame({"date": pd.to_datetime(df[dcol]).dt.normalize(),
                        "foreign_net_val": net})
    return out.dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)


def get_foreign(symbol: str) -> pd.DataFrame:
    """Giá trị mua ròng của khối ngoại theo ngày (đồng). Rỗng nếu không lấy được."""
    symbol = symbol.upper()
    path = _cache_file("fr", symbol)
    cached = _read_cache(path, SLOW_CACHE_HOURS)
    if cached is not None:
        return cached
    errors = []
    for name, fn in (("cafef", _foreign_cafef), ("vndirect", _foreign_vndirect)):
        try:
            df = fn(symbol)
            df.to_csv(path, index=False)
            log.info("Khối ngoại %s: %d phiên từ %s", symbol, len(df), name)
            return df
        except Exception as e:
            errors.append(f"{name}: {e}")
    if errors:
        log.info("Khối ngoại %s: %s", symbol, " | ".join(errors))
        stale = _read_cache(path, None)
        return stale if stale is not None else pd.DataFrame(columns=["date", "foreign_net_val"])


# --------------------------------------------------------------------------- #
# Chỉ số cơ bản theo quý
# --------------------------------------------------------------------------- #
REPORT_LAG_DAYS = 45  # BCTC quý thường công bố trong ~45 ngày sau khi hết quý


def _fundamentals_vnstock(symbol: str) -> pd.DataFrame:
    from vnstock import Vnstock
    _throttle_vnstock()
    stock = Vnstock().stock(symbol=symbol, source="VCI")
    raw = stock.finance.ratio(period="quarter", lang="en", dropna=True)
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[-1]) for c in df.columns]
    df.columns = [str(c).strip() for c in df.columns]

    def find(pred):
        for c in df.columns:
            if pred(c.lower()):
                return c
        return None

    ycol = find(lambda c: c in ("yearreport", "year"))
    qcol = find(lambda c: c in ("lengthreport", "quarter"))
    pe = find(lambda c: c.replace(" ", "") in ("p/e", "pe"))
    pb = find(lambda c: c.replace(" ", "") in ("p/b", "pb"))
    roe = find(lambda c: c.startswith("roe"))
    if not (ycol and qcol):
        raise DataError("không nhận diện được cột năm/quý")
    year = pd.to_numeric(df[ycol], errors="coerce")
    q = pd.to_numeric(df[qcol], errors="coerce")
    ok = year.notna() & q.between(1, 4)
    quarter_end = pd.PeriodIndex.from_fields(
        year=year[ok].astype(int), quarter=q[ok].astype(int), freq="Q"
    ).to_timestamp(how="end").normalize()
    out = pd.DataFrame({"date": quarter_end + pd.Timedelta(days=REPORT_LAG_DAYS)})
    for name, col in (("pe", pe), ("pb", pb), ("roe", roe)):
        out[name] = pd.to_numeric(df.loc[ok, col], errors="coerce").values if col else np.nan
    if roe and out["roe"].abs().median() > 1.5:  # dạng phần trăm -> tỷ lệ
        out["roe"] = out["roe"] / 100.0
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)


def get_fundamentals(symbol: str) -> pd.DataFrame:
    """P/E, P/B, ROE theo quý, đánh dấu theo NGÀY CÔNG BỐ ước tính (tránh nhìn trước)."""
    symbol = symbol.upper()
    path = _cache_file("fu", symbol)
    cached = _read_cache(path, SLOW_CACHE_HOURS * 3)
    if cached is not None:
        return cached
    try:
        df = _fundamentals_vnstock(symbol)
        df.to_csv(path, index=False)
        return df
    except Exception as e:
        log.info("Cơ bản %s: %s", symbol, e)
        stale = _read_cache(path, None)
        return stale if stale is not None else pd.DataFrame(columns=["date", "pe", "pb", "roe"])
