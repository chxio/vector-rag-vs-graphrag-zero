"""Draft questions with one model call and check each with a second.

Multi-issue groups come from links people wrote between issues, not from
embeddings, so the question set does not favour either system.
"""
import json
import random
import re
from collections import Counter

from .corpus import references
from .models import ModelError

# An issue linked from more places than this is a hub, such as a maintainer's
# catch-all thread. In round 1 one hub decided 15 of 17 multi-issue questions.
MAX_LINKS = 3

DRAFT = """Write one evaluation question about the GitHub issues below.
{kind}
Write it as a user would ask it, before knowing these issues exist. Do not mention issue numbers or copy a title.
Return only JSON: {{"question": "..."}}

{context}"""
KINDS = {
    "lookup": "It must be a specific factual question that this one issue answers.",
    "multi": "It must need facts from at least two of the issues to answer fully.",
}
CHECK = """Which of the GitHub issues below hold facts needed to fully answer the question? Be strict.
Return only JSON: {{"answerable": true or false, "needed": [issue numbers]}}
"answerable" means the issues together fully answer it.

Question: {question}

Issues:
{context}"""


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON in the model's reply")
    return json.loads(match.group())


def pools(issues, past, seed):
    """Shuffled groups of issues for each kind, without hubs or issues used in past rounds."""
    known = {i["number"] for i in issues}
    links = {i["number"]: references(i, known) for i in issues}
    popularity = Counter(n for targets in links.values() for n in targets)
    out = past | {n for n, count in popularity.items() if count > MAX_LINKS}
    linked = [[n, *[t for t in targets if t not in out][:3]] for n, targets in links.items() if n not in out]
    multi = [g for g in linked if len(g) >= 2]
    out |= {n for g in multi for n in g}  # lookups must not use up the scarcer linked issues
    result = {
        "multi": multi,
        "lookup": [[i["number"]] for i in issues
                   if i["number"] not in out and len(i["body"].split()) > 60 and i["comments"]],
    }
    rng = random.Random(seed)
    for kind, pool in result.items():
        rng.shuffle(pool)
        print(f"  {len(pool)} {kind} groups to draw from")
    return result


def as_context(members):
    return "\n\n".join(f"#{i['number']} {i['title']}\n{i['body'][:1800]}\n" + "\n".join(i["comments"])[:1500]
                       for i in members)


def draft(issues, chat, per_kind, past=frozenset(), seed=7):
    """Draft until per_kind questions of each kind are kept. No issue serves two kept questions.

    The kinds take turns, so an early stop leaves a balanced set.
    """
    by_number = {i["number"]: i for i in issues}
    waiting = pools(issues, set(past), seed)
    kept, used, rows, failures = Counter(), set(), [], 0
    while True:
        open_kinds = [k for k in waiting if kept[k] < per_kind and waiting[k]]
        if not open_kinds:
            return rows
        kind = min(open_kinds, key=lambda k: kept[k])
        group = waiting[kind].pop()
        if used & set(group):
            continue
        context = as_context([by_number[n] for n in group])
        try:
            question = parse_json(chat(DRAFT.format(kind=KINDS[kind], context=context)))["question"]
            verdict = parse_json(chat(CHECK.format(question=question, context=context)))
            needed = sorted({int(i) for i in verdict["needed"]} & set(group))
            approved = verdict["answerable"] is True and len(needed) >= (2 if kind == "multi" else 1)
            rows.append({"id": f"{kind}-{len(rows) + 1:03d}", "kind": kind, "question": question, "issues": needed,
                         "approved": approved, "checked_by": "model"})
            failures = 0
            if approved:
                kept[kind] += 1
                used |= set(group)
            print(f"  {rows[-1]['id']}: {'kept' if approved else 'rejected'} "
                  f"({kept['lookup']} lookup, {kept['multi']} multi)", flush=True)
        except (ValueError, KeyError, TypeError) as error:
            print(f"  skipped a {kind} draft: {error}", flush=True)
        except ModelError as error:
            failures += 1
            print(f"  model error: {error}", flush=True)
            if failures == 3:
                print("  Stopping early after three model errors in a row.")
                return rows
