"""Score answers: claim coverage (LLM judge), issue recall and precision (no LLM)."""
import random
import re
from statistics import mean, median

from .questions import parse_json

JUDGE = """Decide whether the answer states each claim. Judge meaning, not wording.
Return only JSON: {{"stated": [true or false for each claim, in order]}}

Question: {question}

Claims:
{claims}

Answer:
{answer}"""


def cited_issues(text):
    return {int(n) for n in re.findall(r"(?<!\w)#(\d+)\b", text)} | {int(n) for n in re.findall(r"/issues/(\d+)\b", text)}


def judge(llm, question, answer, model):
    claims = "\n".join(f"{i}. {c}" for i, c in enumerate(question["claims"], 1))
    prompt = JUDGE.format(question=question["question"], claims=claims, answer=answer)
    stated = parse_json(llm.chat(prompt, model))["stated"]
    if len(stated) != len(question["claims"]) or not all(isinstance(s, bool) for s in stated):
        raise ValueError(f"judge gave an unusable verdict for {question['id']}: {stated}")
    return stated


def score(question, answer, stated):
    gold, cited = set(question["issues"]), cited_issues(answer["answer"])
    return {
        "id": question["id"], "kind": question["kind"], "system": answer["system"],
        "coverage": sum(stated) / len(stated),
        "issue_recall": len(gold & cited) / len(gold),
        "issue_precision": len(gold & cited) / len(cited) if cited else 0.0,
        "seconds": answer["seconds"], "stated": stated,
    }


def paired_interval(rows, kind, a="zero", b="vector", rounds=5000, seed=7):
    """Bootstrap 95% interval for the coverage difference a - b on the same questions."""
    by = {(r["id"], r["system"]): r["coverage"] for r in rows if r["kind"] == kind}
    ids = sorted({i for i, _ in by if (i, a) in by and (i, b) in by})
    if len(ids) < 2:
        return None
    diffs = [by[i, a] - by[i, b] for i in ids]
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(rounds))
    return mean(diffs), means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def verdict(interval):
    if interval is None:
        return "Not enough questions to compare."
    _, low, high = interval
    if low > 0:
        return "Zero is ahead."
    if high < 0:
        return "Vector RAG is ahead."
    return "Inconclusive: the interval includes zero."


def report(rows, checked_by_model=False):
    lines = ["# Results", "", "| Questions | System | n | Claim coverage | Issue recall | Issue precision | Median seconds |",
             "|---|---|---|---|---|---|---|"]
    for kind in ("lookup", "multi"):
        for system in ("vector", "zero"):
            part = [r for r in rows if r["kind"] == kind and r["system"] == system]
            if part:
                values = [f"{mean(r[m] for r in part):.0%}" for m in ("coverage", "issue_recall", "issue_precision")]
                lines.append(f"| {kind} | {system} | {len(part)} | {' | '.join(values)} | {median(r['seconds'] for r in part):.1f} |")
    lines += ["", "## Zero minus vector RAG, claim coverage", ""]
    for kind in ("lookup", "multi"):
        interval = paired_interval(rows, kind)
        detail = "" if interval is None else f" {interval[0]:+.0%} (95% interval {interval[1]:+.0%} to {interval[2]:+.0%})."
        lines.append(f"- **{kind}:**{detail} {verdict(interval)}")
    lines += ["", "The two systems use different embedding and answer models, so this compares whole products, not graph versus no graph.", ""]
    if checked_by_model:
        lines += ["Questions were written and checked by a model, not by a person. Treat this as a trial result.", ""]
    return "\n".join(lines)
