"""Draft questions, then check them by model or by hand.

Multi-issue groups come from links people wrote between issues, not from
embeddings, so the question set does not favour either system.
"""
import json
import random
import re

from .corpus import references

PROMPT = """Write one evaluation question about the GitHub issues below.
{kind}
Do not mention issue numbers in the question.
Return only JSON: {{"question": "...", "claims": ["short fact a complete answer must state", ...]}}
Give 2 to 5 claims, each fully supported by the issues.

{context}"""
CHECK = """Check an evaluation question against its source issues. Be strict.
Return only JSON: {{"answerable": true or false, "supported": [true or false for each claim, in order]}}
"answerable" means the issues below fully answer the question.{multi}
"supported" means the issues state the claim directly.

Question: {question}

Claims:
{claims}

Issues:
{context}"""
KINDS = {
    "lookup": "It must be a specific factual question that this one issue answers.",
    "multi": "It must need facts from at least two of the issues to answer fully.",
}


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON in the model's reply")
    return json.loads(match.group())


def groups(issues, per_kind, seed=7):
    by_number = {i["number"]: i for i in issues}
    linked = [[i["number"], *references(i, set(by_number))[:4]] for i in issues]
    multi = [g for g in linked if len(g) >= 3]
    single = [[i["number"]] for i in issues if len(i["body"].split()) > 60 and i["comments"]]
    rng = random.Random(seed)
    for kind, pool in (("lookup", single), ("multi", multi)):
        for numbers in rng.sample(pool, min(per_kind, len(pool))):
            yield kind, [by_number[n] for n in numbers]


def as_context(members):
    return "\n\n".join(
        f"#{i['number']} {i['title']}\n{i['body'][:3000]}\n" + "\n".join(i["comments"])[:3000] for i in members)


def check(rows, issues, llm):
    """Drop unsupported claims and approve what is left. Used when no person reviews."""
    by_number = {i["number"]: i for i in issues}
    for row in rows:
        members = [by_number[n] for n in row["issues"]]
        multi = " It must also need more than one of them." if row["kind"] == "multi" else ""
        claims = "\n".join(f"{i}. {c}" for i, c in enumerate(row["claims"], 1))
        row["checked_by"] = "model"
        try:
            data = parse_json(llm.chat(CHECK.format(
                multi=multi, question=row["question"], claims=claims, context=as_context(members))))
            supported = data["supported"]
            if len(supported) != len(row["claims"]):
                raise ValueError("wrong number of verdicts")
            row["claims"] = [c for c, ok in zip(row["claims"], supported) if ok is True]
            row["approved"] = data["answerable"] is True and len(row["claims"]) >= 2
        except (ValueError, KeyError, TypeError) as error:
            row["approved"] = False
            print(f"  {row['id']} rejected: {error}")
    return rows


def draft(issues, llm, per_kind):
    rows = []
    for kind, members in groups(issues, per_kind):
        context = as_context(members)
        try:
            data = parse_json(llm.chat(PROMPT.format(kind=KINDS[kind], context=context)))
            row = {"id": f"{kind}-{len(rows) + 1:02d}", "kind": kind, "question": data["question"],
                   "claims": data["claims"], "issues": [i["number"] for i in members], "approved": False}
        except (ValueError, KeyError) as error:
            print(f"  skipped one {kind} draft: {error}")
            continue
        rows.append(row)
    return rows
