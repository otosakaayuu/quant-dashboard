"""Jalur berkas dan konfigurasi bersama."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
OUT_FILE = Path(os.environ.get("OUT_FILE", ROOT / "docs" / "data.json"))
CONFIG = Path(os.environ.get("CONFIG", ROOT / "config.json"))


def load_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))
