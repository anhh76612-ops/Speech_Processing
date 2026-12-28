"""Đọc `config.toml`. Đặt biến môi trường XLTN_CONFIG để dùng tệp khác."""
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

with open(os.environ.get("XLTN_CONFIG", ROOT / "config.toml"), "rb") as _handle:
    CONFIG = tomllib.load(_handle)
