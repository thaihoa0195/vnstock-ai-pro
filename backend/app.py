"""API FastAPI + phục vụ giao diện tĩnh.

Chạy:  uvicorn backend.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import STATIC_DIR
from .data import DataError
from .service import Service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="VN-Stock AI Pro", version="2.0")
svc = Service()
SYMBOL_RE = re.compile(r"^[A-Z0-9]{3,10}$")


def _watchdog():
    while True:
        try:
            svc.ensure_fresh()
        except Exception:
            logging.exception("watchdog")
        time.sleep(600)


@app.on_event("startup")
def _startup():
    threading.Thread(target=_watchdog, daemon=True).start()


def _need_ready():
    if not svc.ready():
        raise HTTPException(503, detail=svc.status_dict())


def _sym(symbol: str) -> str:
    s = symbol.upper().strip()
    if not SYMBOL_RE.match(s):
        raise HTTPException(400, detail="Mã cổ phiếu không hợp lệ")
    return s


@app.get("/api/status")
def status():
    return svc.status_dict()


@app.get("/api/market")
def market():
    try:
        return svc.market()
    except DataError as e:
        raise HTTPException(502, detail=str(e))


@app.get("/api/history/{symbol}")
def history(symbol: str, days: int = 500):
    try:
        return svc.history(_sym(symbol), max(60, min(days, 3000)))
    except DataError as e:
        raise HTTPException(404, detail=str(e))


@app.get("/api/predict/{symbol}")
def predict(symbol: str):
    _need_ready()
    try:
        return svc.predict(_sym(symbol))
    except DataError as e:
        raise HTTPException(404, detail=str(e))


@app.get("/api/scan")
def scan(exchange: str = "", min_liq: float = 1e9, q: str = "", sort: str = "p10", limit: int = 200):
    _need_ready()
    return svc.scan(exchange=exchange, min_liq=min_liq, q=q[:30], sort=sort,
                    limit=max(10, min(limit, 2000)))


@app.get("/api/top")
def top():
    _need_ready()
    return svc.top_picks()


@app.get("/api/symbols")
def symbols():
    return svc.symbol_list()


@app.get("/api/backtest")
def backtest():
    if svc.backtest is None:
        raise HTTPException(503, detail="Đang chạy kiểm thử walk-forward, vui lòng quay lại sau.")
    return svc.backtest


@app.get("/api/track")
def track():
    return svc.track_record()


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(Exception)
def _unhandled(_, exc):
    logging.exception("Lỗi không mong muốn")
    return JSONResponse(status_code=500, content={"detail": str(exc)})
