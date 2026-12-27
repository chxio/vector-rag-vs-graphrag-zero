"""Runs on invented issues, a fake model and a fake Zero server.

This proves the plumbing. It says nothing about how good either system is.
"""
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ragpoc import corpus, evaluate, models, questions, settings, zero
from ragpoc.baseline import Baseline
from ragpoc.files import read_jsonl, write_jsonl

ROOT = Path(__file__).parent.parent
ISSUES = [
    {"number": 1, "title": "Indexing stops on rate limit", "body": "The indexer stops when the model returns 429. " * 12,
     "comments": ["Same cause as #2, see also #3"], "comments_cut": 0},
    {"number": 2, "title": "Retry setting is ignored", "body": "max_retries has no effect during indexing. " * 12,
     "comments": ["Fixed by reading max_retries from the config"], "comments_cut": 0},
    {"number": 3, "title": "Add request queue", "body": "A queue would smooth bursts of requests. " * 12, "comments": ["ok"], "comments_cut": 0},
    {"number": 4, "title": "Export the graph", "body": "I want to export the finished graph to a file. " * 12, "comments": ["Use the parquet output"], "comments_cut": 0},
]
FAKE_ZERO = """
import json, sys
from mcp.server import MCPServer
from starlette.responses import JSONResponse
app = MCPServer("fake")
@app.tool()
def query(query: str) -> str:
    chunks = [{"reference": f"microsoft/graphrag#issue:{n}"} for n in (1, 2, 2)]
    return json.dumps({"answer": None, "chunk_count": 3, "top_chunks": chunks,
                       "diagnostics": [{"source": "query_rewrite"}, {"source": "answer_generation"}]})
@app.custom_route("/preload-status", methods=["GET"])
async def status(request):
    return JSONResponse({"ready": True, "state": "completed"})
app.run("streamable-http", port=int(sys.argv[1]))
"""


class FakeEmbedder:
    def passages(self, texts):
        out = np.zeros((len(texts), 64))
        for row, text in zip(out, texts):
            for w in re.findall(r"\w+", text.lower()):
                row[sum(map(ord, w)) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def query(self, text):
        return self.passages([text])[0]


def fake_chat(prompt):
    numbers = sorted({int(n) for n in re.findall(r"(?m)^#(\d+) ", prompt)})
    if "Write one evaluation question" in prompt:
        return '```json\n{"question": "Why does indexing stop?"}\n```'
    return json.dumps({"answerable": True, "needed": numbers})


@pytest.fixture
def zero_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen([sys.executable, "-c", FAKE_ZERO, str(port)])
    yield f"http://127.0.0.1:{port}"
    process.terminate()
    process.wait()


def test_full_run(tmp_path, monkeypatch, capsys, zero_url):
    from ragpoc import __main__ as cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(models, "Embedder", FakeEmbedder)
    monkeypatch.setattr(models, "chat", fake_chat)
    monkeypatch.setattr(settings, "ZERO_URL", zero_url)
    write_jsonl("data/issues.jsonl", ISSUES)
    for command in ("index", "draft", "retrieve", "score"):
        monkeypatch.setattr(sys, "argv", ["ragpoc", command])
        cli.main()
    asked = [q for q in read_jsonl("questions/questions.jsonl") if q["approved"]]
    rows = read_jsonl("results/scores.jsonl")
    assert {q["kind"] for q in asked} == {"lookup", "multi"} and len(rows) == 4 * len(asked)
    multi = next(r for r in rows if r["kind"] == "multi" and r["system"] == "zero")
    assert multi["recall"] == pytest.approx(2 / 3) and not multi["complete"] and multi["distinct_issues"] == 2
    assert "Decision" in capsys.readouterr().out


def test_draft_keeps_finished_work_when_the_model_stops():
    replies = iter(['{"question": "q"}', '{"answerable": true, "needed": [1]}',
                    '{"question": "q"}', '{"answerable": true, "needed": [4, 99]}'])

    def chat(prompt):
        try:
            return next(replies)
        except StopIteration:
            raise models.ModelError("allowance used up")
    rows = questions.draft(ISSUES, chat, 9)
    assert len(rows) == 2 and all(set(r["issues"]) <= {1, 2, 3, 4} for r in rows)


def test_draft_replaces_rejects_and_never_reuses_issues():
    issues = [{"number": n, "title": "t", "body": "word " * 80 + (f"#100 #{n + 1}" if n % 2 else ""), "comments": ["c"]}
              for n in range(1, 31)] + [
              {"number": n, "title": "t", "body": "word " * 80, "comments": ["c"]} for n in range(40, 50)] + [{"number": 100, "title": "hub", "body": "word " * 80, "comments": ["c"]}]
    calls = []

    def chat(prompt):
        if "Which of the GitHub issues" in prompt:
            calls.append(1)
            if len(calls) % 3 == 0:
                return '{"answerable": false, "needed": []}'
        return fake_chat(prompt)
    rows = questions.draft(issues, chat, 4, past={1, 2, 3})
    kept = [r for r in rows if r["approved"]]
    used = [n for r in kept for n in r["issues"]]
    assert sorted(r["kind"] for r in kept) == ["lookup"] * 4 + ["multi"] * 4
    assert len(rows) > len(kept) and len(used) == len(set(used))
    assert not {1, 2, 3, 100} & set(used)


def test_zero_reply_is_rejected_when_chunks_are_hidden_or_retrieval_failed():
    chunk = {"reference": "a/b#issue:5"}
    assert zero.issues_in(json.dumps({"chunk_count": 1, "top_chunks": [chunk], "diagnostics": []})) == [5]
    with pytest.raises(SystemExit, match="visible"):
        zero.issues_in(json.dumps({"chunk_count": 50, "top_chunks": [chunk]}))
    with pytest.raises(SystemExit, match="retrieval problem"):
        zero.issues_in(json.dumps({"chunk_count": 1, "top_chunks": [chunk], "diagnostics": [{"source": "embedding"}]}))


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as the fake CLI")
def test_copilot_gets_prompt_on_stdin_without_tools_or_other_secrets(tmp_path, monkeypatch):
    fake = tmp_path / "copilot"
    fake.write_text('#!/bin/sh\necho "$@"\ncat\necho\nenv\n')
    fake.chmod(0o755)
    for key, value in {"PATH": f"{tmp_path}:/usr/bin:/bin", "CHAT_MODEL": "m",
                       "COPILOT_GITHUB_TOKEN": "t", "GITHUB_TOKEN": "other-secret"}.items():
        monkeypatch.setenv(key, value)
    prompt = "long prompt " * 20000
    out = models.chat(prompt)
    assert prompt.strip() in out and "--available-tools= --model m" in out
    assert "other-secret" not in out


def test_chunks_cover_every_word_and_overlap():
    words = [f"w{i}" for i in range(500)]
    chunks = corpus.chunk([{"number": 9, "title": "T", "body": " ".join(words), "comments": []}])
    bodies = [c["text"].split("\n", 1)[1].split() for c in chunks]
    assert set(sum(bodies, [])) == set(words)
    assert bodies[0][-40:] == bodies[1][:40]


def test_references_ignore_unknown_and_self():
    issue = {"number": 1, "body": "see #2 and #99, owner/repo#3, https://github.com/a/b/issues/4", "comments": ["#1"]}
    assert corpus.references(issue, {1, 2, 3, 4}) == [2, 4]


def test_hybrid_finds_exact_term_that_vectors_miss():
    chunks = [{"issue": i, "text": t} for i, t in enumerate(["alpha", "beta", "gamma E1042"])]
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=float)

    def query(text):
        return np.array([1.0, 0.0])
    assert Baseline(chunks, vectors, query, 1).retrieve("E1042") == [2]
    assert Baseline(chunks, vectors, query, 1, hybrid=False).retrieve("E1042") == [0]


def test_decision_rule():
    flat = (0.0, -0.1, 0.1)
    assert evaluate.decision((0.2, 0.1, 0.3), flat).startswith("Recommend Zero")
    assert evaluate.decision((0.2, 0.1, 0.3), (-0.2, -0.3, -0.1)).startswith("Inconclusive")
    assert evaluate.decision((-0.2, -0.3, -0.1), flat).startswith("Keep vector")
    assert evaluate.decision((0.1, -0.1, 0.3), flat).startswith("Inconclusive")


def test_config_matches_code():
    text = (ROOT / "config/repo-mind-light.yml").read_text()
    assert re.search(rf"slug: {settings.SLUG}\s", text)
    assert re.search(rf"max_chunks: {settings.BUDGET}\s", text)
    assert re.search(r"code_search:\n\s+enabled: false", text)
