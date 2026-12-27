import argparse
import asyncio
from pathlib import Path

import numpy as np

from . import corpus, evaluate, models, questions, settings, zero
from .baseline import Baseline
from .files import read_jsonl, write_jsonl

ISSUES = "data/issues.jsonl"
SIZES = {"large": (220, 40), "small": (40, 8)}  # words per chunk, words of overlap
BASELINES = {"dense": ("large", False), "vector": ("large", True), "small": ("small", True)}
QUESTIONS, RETRIEVED = "questions/questions.jsonl", "results/retrieved.jsonl"


def ping(args):
    try:
        print("Model replied:", models.chat("Reply with the single word: ready")[:100])
    except models.ModelError as error:
        raise SystemExit(f"Copilot failed: {error}")


def fetch(args):
    issues = corpus.fetch(settings.SLUG)
    write_jsonl(ISSUES, issues)
    print(f"Saved {len(issues)} issues. {sum(1 for i in issues if i['comments_cut'])} lost comments past the first 100.")


def index(args):
    embedder = models.Embedder()
    for size, (words, overlap) in SIZES.items():
        chunks = corpus.chunk(read_jsonl(ISSUES), words, overlap)
        write_jsonl(f"data/chunks-{size}.jsonl", chunks)
        np.save(f"data/vectors-{size}.npy", embedder.passages([c["text"] for c in chunks]))
        print(f"Embedded {len(chunks)} {size} chunks.", flush=True)


def draft(args):
    if Path(QUESTIONS).exists():
        print(f"Using the saved {QUESTIONS}. Delete it to draft new questions.")
        return
    past = {n for path in Path("results").glob("round-*/questions.jsonl") for q in read_jsonl(path) for n in q["issues"]}
    rows = questions.draft(read_jsonl(ISSUES), models.chat, args.per_kind, past, args.seed)
    write_jsonl(QUESTIONS, rows)
    print(f"Kept {sum(r['approved'] for r in rows)} of {len(rows)} questions.")


def retrieve(args):
    todo = [q for q in read_jsonl(QUESTIONS) if q["approved"]]
    if not todo:
        raise SystemExit("No approved questions.")
    rows = []

    def save(system):
        return lambda q, issues: rows.append({"id": q["id"], "system": system, "issues": issues})

    embedder = models.Embedder()
    for system, (size, hybrid) in BASELINES.items():
        baseline = Baseline(read_jsonl(f"data/chunks-{size}.jsonl"), np.load(f"data/vectors-{size}.npy"),
                            embedder.query, settings.BUDGET, hybrid)
        for q in todo:
            save(system)(q, baseline.retrieve(q["question"]))
    zero.wait_ready(settings.ZERO_URL)
    asyncio.run(zero.retrieve_all(settings.ZERO_URL, todo, save("zero")))
    write_jsonl(RETRIEVED, rows)


def score(args):
    by_id = {q["id"]: q for q in read_jsonl(QUESTIONS) if q["approved"]}
    rows = [evaluate.score(by_id[r["id"]], r["system"], r["issues"]) for r in read_jsonl(RETRIEVED) if r["id"] in by_id]
    write_jsonl("results/scores.jsonl", rows)
    text = evaluate.report(rows, any(q.get("checked_by") == "model" for q in by_id.values()))
    Path("results/report.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(prog="ragpoc")
    commands = parser.add_subparsers(required=True)
    for function in (ping, fetch, index, draft, retrieve, score):
        sub = commands.add_parser(function.__name__)
        sub.set_defaults(function=function)
        if function is draft:
            sub.add_argument("--per-kind", type=int, default=20)
            sub.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
