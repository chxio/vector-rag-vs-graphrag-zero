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


def groups(issues, per_kind, seed=7):
    """Lookup and multi-issue groups in turn, so an early stop leaves a balanced set."""
    by_number = {i["number"]: i for i in issues}
    links = {i["number"]: references(i, set(by_number)) for i in issues}
    popularity = Counter(n for targets in links.values() for n in targets)
    hubs = {n for n, count in popularity.items() if count > MAX_LINKS}
    linked = [[n, *[t for t in targets if t not in hubs][:3]] for n, targets in links.items() if n not in hubs]
    pools = {
        "lookup": [[i["number"]] for i in issues if len(i["body"].split()) > 60 and i["comments"]],
        "multi": [g for g in linked if len(g) >= 2],
    }
    rng = random.Random(seed)
    picks, used = {"lookup": [], "multi": []}, set()
    for kind in ("multi", "lookup"):
        for group in rng.sample(pools[kind], len(pools[kind])):
            if len(picks[kind]) < per_kind and not used & set(group):
                picks[kind].append(group)
                used |= set(group)
    print(f"  {len(hubs)} hub issues left out: {sorted(hubs)}")
    for i in range(per_kind):
        for kind in KINDS:
            if i < len(picks[kind]):
                yield kind, [by_number[n] for n in picks[kind][i]]


def as_context(members):
    return "\n\n".join(f"#{i['number']} {i['title']}\n{i['body'][:1800]}\n" + "\n".join(i["comments"])[:1500]
                       for i in members)


def draft(issues, chat, per_kind):
    rows, failures = [], 0
    for n, (kind, members) in enumerate(groups(issues, per_kind), 1):
        context = as_context(members)
        try:
            question = parse_json(chat(DRAFT.format(kind=KINDS[kind], context=context)))["question"]
            verdict = parse_json(chat(CHECK.format(question=question, context=context)))
            needed = sorted({int(i) for i in verdict["needed"]} & {i["number"] for i in members})
            approved = verdict["answerable"] is True and len(needed) >= (2 if kind == "multi" else 1)
            rows.append({"id": f"{kind}-{n:02d}", "kind": kind, "question": question, "issues": needed,
                         "approved": approved, "checked_by": "model"})
            failures = 0
            print(f"  {rows[-1]['id']}: {'kept' if approved else 'rejected'}", flush=True)
        except (ValueError, KeyError, TypeError) as error:
            print(f"  skipped a {kind} draft: {error}", flush=True)
        except ModelError as error:
            failures += 1
            print(f"  model error: {error}", flush=True)
            if failures == 3:
                print("  Stopping early after three model errors in a row.")
                break
    return rows
