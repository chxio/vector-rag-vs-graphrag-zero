import os

SLUG = "microsoft/graphrag"  # must match config/repo-mind-light.yml
ZERO_URL = "http://127.0.0.1:8000"
BUDGET = 10  # chunks per question for every system; must match max_chunks


def need(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set.")
    return value
