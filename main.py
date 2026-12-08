"""Điểm vào tương thích với cấu hình Render cũ (uvicorn main:app)."""
import os

import uvicorn

from backend.app import app  # noqa: F401

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
