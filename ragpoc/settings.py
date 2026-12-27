"""Settings from the environment, with a tiny .env reader."""
import os
from pathlib import Path

SLUG = "microsoft/graphrag"  # must match config/repo-mind-light.yml
ZERO_URL = "http://127.0.0.1:8000"


def load_env(path=".env"):
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def need(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value
