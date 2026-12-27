"""Score retrieval against the issues each question needs. No model is involved."""
import random
from statistics import mean

NAMES = {"dense": "Vector only", "vector": "Vector + BM25", "small": "Vector + BM25, small chunks",
         "zero": "GraphRAG Zero"}


def score(question, system, retrieved):
    gold = set(question["issues"])
    found = gold & set(retrieved)
    return {"id": question["id"], "kind": question["kind"], "system": system,
            "recall": len(found) / len(gold), "complete": found == gold,
            "distinct_issues": len(set(retrieved)), "chunks": len(retrieved)}


def paired_interval(rows, kind, a="zero", b="vector", rounds=5000, seed=7):
    """Bootstrap 95% interval for the recall difference a - b on the same questions."""
    by = {(r["id"], r["system"]): r["recall"] for r in rows if r["kind"] == kind}
    ids = sorted({i for i, _ in by if (i, a) in by and (i, b) in by})
    if len(ids) < 2:
        return None
    diffs = [by[i, a] - by[i, b] for i in ids]
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(rounds))
    return mean(diffs), means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def decision(multi, lookup):
    """The rule in PROBLEM_STATEMENT.md."""
    if multi is None or lookup is None:
        return "Inconclusive: not enough questions."
    if multi[2] < 0:
        return "Keep vector RAG: it is ahead on multi-issue questions."
    if multi[1] > 0 and lookup[0] >= -0.05:
        return "Recommend Zero for this use."
    return "Inconclusive. Keep vector RAG, because it is simpler."


def report(rows, checked_by_model):
    lines = ["# Results", "", "| Questions | System | n | Recall | All needed issues found | Distinct issues in 10 chunks |",
             "|---|---|---|---|---|---|"]
    for kind in ("lookup", "multi"):
        for system, name in NAMES.items():
            part = [r for r in rows if r["kind"] == kind and r["system"] == system]
            if part:
                lines.append(f"| {kind} | {name} | {len(part)} | {mean(r['recall'] for r in part):.0%} | "
                             f"{mean(r['complete'] for r in part):.0%} | {mean(r['distinct_issues'] for r in part):.1f} |")
    control = [paired_interval(rows, kind, b="small") for kind in ("lookup", "multi")]
    lines += ["", "## GraphRAG Zero minus vector + BM25, recall", ""]
    intervals = {kind: paired_interval(rows, kind) for kind in ("lookup", "multi")}
    for kind, interval in intervals.items():
        lines.append(f"- **{kind}:** " + ("not enough questions" if interval is None else
                     f"{interval[0] * 100:+.0f} points (95% interval {interval[1] * 100:+.0f} to {interval[2] * 100:+.0f})"))
    lines += ["", f"**Decision:** {decision(intervals['multi'], intervals['lookup'])}", "",
              "The systems use different embedding models, so a gap may not come from the graph."]
    if None not in control:
        lines += ["", "Against the small-chunk baseline, a check added after the first run, Zero's difference is "
                  + " and ".join(f"{c[0] * 100:+.0f} points ({c[1] * 100:+.0f} to {c[2] * 100:+.0f}) on {kind}"
                                 for kind, c in zip(("lookup", "multi"), control)) + "."]
    if checked_by_model:
        lines += ["", "Questions were written and checked by a model, not by a person."]
    return "\n".join(lines) + "\n"
