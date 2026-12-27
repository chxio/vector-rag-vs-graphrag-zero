import argparse
import asyncio
import hashlib
import os
import time
from pathlib import Path

import numpy as np

from . import corpus, evaluate, questions, settings, zero
from .baseline import Baseline
from .files import read_jsonl, write_jsonl
from .llm import LLM

ISSUES, CHUNKS, VECTORS = "data/issues.jsonl", "data/chunks.jsonl", "data/vectors.npy"
QUESTIONS = "questions/questions.jsonl"


def approved():
    rows = [q for q in read_jsonl(QUESTIONS) if q["approved"]]
    if not rows:
        raise SystemExit(f"No approved questions. Check {QUESTIONS} and set \"approved\": true on the good ones.")
    return rows


def fetch(args):
    issues = corpus.fetch(settings.SLUG)
    write_jsonl(ISSUES, issues)
    cut = sum(1 for i in issues if i["comments_cut"])
    print(f"Saved {len(issues)} issues. {cut} have more than 100 comments and were cut.")


def index(args):
    chunks = corpus.chunk(read_jsonl(ISSUES))
    started = time.perf_counter()
    vectors = LLM().embed([c["text"] for c in chunks])
    write_jsonl(CHUNKS, chunks)
    np.save(VECTORS, vectors)
    print(f"Embedded {len(chunks)} chunks in {time.perf_counter() - started:.0f} s.")


def draft(args):
    if Path(QUESTIONS).exists() and not args.force:
        raise SystemExit(f"{QUESTIONS} exists. Use --force to replace it.")
    rows = questions.draft(read_jsonl(ISSUES), LLM(), args.per_kind)
    write_jsonl(QUESTIONS, rows)
    print(f"Drafted {len(rows)} questions. Check each one, then set \"approved\": true.")


def check(args):
    rows = questions.check(read_jsonl(QUESTIONS), read_jsonl(ISSUES), LLM())
    write_jsonl(QUESTIONS, rows)
    print(f"Approved {sum(r['approved'] for r in rows)} of {len(rows)} questions.")


def ping(args):
    print("Model replied:", LLM().chat("Reply with the single word: ready")[:100])


def ping_zero(args):
    zero.wait_ready(settings.ZERO_URL)
    question = [{"id": "ping", "question": "Why does indexing fail with rate limit errors?"}]
    asyncio.run(zero.ask_all(settings.ZERO_URL, question, lambda q, text, s: print(f"{s:.1f} s\n{zero.outline(text)}")))


def run(args):
    todo, rows = approved(), []

    def save(q, text, seconds):
        rows.append({"id": q["id"], "system": args.system, "answer": text, "seconds": seconds})
        write_jsonl(f"results/answers-{args.system}.jsonl", rows)
        print(f"  {q['id']}: {seconds:.1f} s", flush=True)

    if args.system == "zero":
        zero.wait_ready(settings.ZERO_URL)
        asyncio.run(zero.ask_all(settings.ZERO_URL, todo, save))
        return
    system = Baseline(read_jsonl(CHUNKS), np.load(VECTORS), LLM(), k=args.k, hybrid=not args.dense_only)
    for q in todo:
        started = time.perf_counter()
        text = system.ask(q["question"])
        save(q, text, time.perf_counter() - started)


def score(args):
    by_id, llm = {q["id"]: q for q in approved()}, LLM()
    answers = [a for s in ("vector", "zero") if Path(f"results/answers-{s}.jsonl").exists()
               for a in read_jsonl(f"results/answers-{s}.jsonl") if a["id"] in by_id]
    # Shuffled by hash, and the judge is never told which system answered.
    answers.sort(key=lambda a: hashlib.sha256((a["id"] + a["system"]).encode()).hexdigest())
    model = os.environ.get("JUDGE_MODEL") or None
    rows = [evaluate.score(by_id[a["id"]], a, evaluate.judge(llm, by_id[a["id"]], a["answer"], model)) for a in answers]
    write_jsonl("results/scores.jsonl", rows)
    text = evaluate.report(rows, any(q.get("checked_by") == "model" for q in by_id.values()))
    Path("results/report.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    settings.load_env()
    parser = argparse.ArgumentParser(prog="ragpoc")
    commands = parser.add_subparsers(required=True)
    for name, function in (("ping", ping), ("ping-zero", ping_zero), ("fetch", fetch), ("index", index), ("draft", draft),
                           ("check", check), ("run", run), ("score", score)):
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        if name == "draft":
            sub.add_argument("--per-kind", type=int, default=20)
            sub.add_argument("--force", action="store_true")
        if name == "run":
            sub.add_argument("system", choices=["vector", "zero"])
            sub.add_argument("--k", type=int, default=50, help="chunks given to the answer model")
            sub.add_argument("--dense-only", action="store_true", help="vector search without BM25")
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
