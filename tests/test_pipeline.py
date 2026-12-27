"""End-to-end run on invented issues, a fake model and a fake Zero server.

This proves the plumbing. It says nothing about how good either system is.
"""
import json
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from ragpoc import corpus, evaluate, questions, zero
from ragpoc.baseline import Baseline
from ragpoc.files import read_jsonl, write_jsonl
from ragpoc.llm import LLM

ROOT = Path(__file__).parent.parent
ISSUES = [
    {"number": 1, "title": "Indexing stops on rate limit", "body": "The indexer stops when the model returns 429. " * 12,
     "comments": ["Same cause as #2, see also #3"], "comments_cut": 0},
    {"number": 2, "title": "Retry setting is ignored", "body": "max_retries has no effect during indexing. " * 12,
     "comments": ["Fixed by reading max_retries from the config"], "comments_cut": 0},
    {"number": 3, "title": "Add request queue", "body": "A queue would smooth bursts of requests. " * 12, "comments": ["ok"], "comments_cut": 0},
]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeModel(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            data = []
            for i, text in enumerate(body["input"]):
                v = np.zeros(64)
                for w in re.findall(r"\w+", text.lower()):
                    v[sum(map(ord, w)) % 64] += 1
                data.append({"index": i, "embedding": v.tolist()})
            out = {"data": data}
        else:
            prompt = body["messages"][0]["content"]
            if "evaluation question" in prompt:
                text = '```json\n{"question": "Why does indexing stop?", "claims": ["429 errors", "retries ignored"]}\n```'
            elif "Decide whether" in prompt:
                text = '{"stated": [true, false]}'
            else:
                text = "Rate limits stop it (#1)."
            out = {"choices": [{"message": {"content": text}}]}
        raw = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


FAKE_ZERO = """
import sys
from mcp.server import MCPServer
from starlette.responses import JSONResponse
app = MCPServer("fake")
@app.tool()
def query(query: str) -> str:
    return "Rate limits and ignored retries (#1, #2)."
@app.custom_route("/preload-status", methods=["GET"])
async def status(request):
    return JSONResponse({"ready": True, "state": "completed"})
app.run("streamable-http", port=int(sys.argv[1]))
"""


@pytest.fixture
def model_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


@pytest.fixture
def zero_url():
    port = free_port()
    process = subprocess.Popen([sys.executable, "-c", FAKE_ZERO, str(port)])
    yield f"http://127.0.0.1:{port}"
    process.terminate()
    process.wait()


def test_full_run(tmp_path, monkeypatch, capsys, model_url, zero_url):
    from ragpoc import __main__ as cli
    monkeypatch.chdir(tmp_path)
    for key, value in {"LLM_BASE_URL": model_url, "EMBED_MODEL": "e", "CHAT_MODEL": "c", "JUDGE_MODEL": "j"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.setattr(cli.settings, "ZERO_URL", zero_url)

    def command(*args):
        monkeypatch.setattr(sys, "argv", ["ragpoc", *args])
        cli.main()

    write_jsonl("data/issues.jsonl", ISSUES)
    command("index")
    command("draft", "--per-kind", "2")
    with pytest.raises(SystemExit, match="No approved"):
        command("run", "vector")
    drafted = read_jsonl("questions/questions.jsonl")
    assert {q["kind"] for q in drafted} == {"lookup", "multi"}
    write_jsonl("questions/questions.jsonl", [q | {"approved": True} for q in drafted])
    command("run", "vector")
    command("run", "zero")
    command("score")
    rows = read_jsonl("results/scores.jsonl")
    assert len(rows) == 2 * len(drafted)
    multi = {r["system"]: r for r in rows if r["kind"] == "multi"}
    assert multi["zero"]["issue_recall"] == pytest.approx(2 / 3)
    assert multi["vector"]["issue_recall"] == pytest.approx(1 / 3)
    assert "whole products" in capsys.readouterr().out


def test_check_drops_unsupported_claims_and_rejects_weak_questions():
    class Checker:
        replies = iter(['{"answerable": true, "supported": [true, false, true]}',
                        '{"answerable": true, "supported": [true, false, false]}',
                        '{"answerable": false, "supported": [true, true, true]}', "not json"])

        def chat(self, prompt):
            return next(self.replies)
    rows = [{"id": str(i), "kind": "lookup", "question": "q", "claims": ["a", "b", "c"], "issues": [1]} for i in range(4)]
    out = questions.check(rows, ISSUES, Checker())
    assert [r["approved"] for r in out] == [True, False, False, False]
    assert out[0]["claims"] == ["a", "c"]
    assert "not by a person" in evaluate.report([], checked_by_model=True)


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as the fake CLI")
def test_copilot_gets_prompt_on_stdin_without_tools_or_other_secrets(tmp_path, monkeypatch):
    fake = tmp_path / "copilot"
    fake.write_text('#!/bin/sh\necho "$@"\ncat\necho\nenv\nls\n')
    fake.chmod(0o755)
    for key, value in {"PATH": f"{tmp_path}:/usr/bin:/bin", "LLM_BACKEND": "copilot", "CHAT_MODEL": "m",
                       "COPILOT_GITHUB_TOKEN": "t", "GITHUB_TOKEN": "other-secret"}.items():
        monkeypatch.setenv(key, value)
    prompt = "long prompt " * 20000
    out = LLM().chat(prompt)
    assert prompt.strip() in out and "--available-tools= --model m" in out
    assert "other-secret" not in out


def test_chunks_cover_every_word_and_overlap():
    words = [f"w{i}" for i in range(500)]
    chunks = corpus.chunk([{"number": 9, "title": "T", "body": " ".join(words), "comments": []}])
    bodies = [c["text"].split("\n", 1)[1].split() for c in chunks]
    assert set(sum(bodies, [])) == set(words)
    assert bodies[0][-40:] == bodies[1][:40]
    assert all(c["text"].startswith("Issue #9: T") for c in chunks)


def test_references_ignore_unknown_and_self():
    issue = {"number": 1, "body": "see #2 and #99, owner/repo#3, https://github.com/a/b/issues/4", "comments": ["#1"]}
    assert corpus.references(issue, {1, 2, 3, 4}) == [2, 4]


def test_hybrid_finds_exact_term_that_vectors_miss():
    class Flat:
        def embed(self, texts):
            return np.array([[1.0, 0.0]])
    chunks = [{"issue": i, "text": t} for i, t in enumerate(["alpha", "beta", "gamma E1042"])]
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=float)
    hybrid = Baseline(chunks, vectors, Flat(), k=1).retrieve("E1042")
    dense = Baseline(chunks, vectors, Flat(), k=1, hybrid=False).retrieve("E1042")
    assert (hybrid[0]["issue"], dense[0]["issue"]) == (2, 0)


def test_verdict_needs_an_interval_clear_of_zero():
    def rows(diffs):
        return [{"id": str(i), "kind": "multi", "system": s, "coverage": 0.5 + (d if s == "zero" else 0)}
                for i, d in enumerate(diffs) for s in ("zero", "vector")]
    assert evaluate.verdict(evaluate.paired_interval(rows([0.2] * 10), "multi")) == "Zero is ahead."
    assert "Inconclusive" in evaluate.verdict(evaluate.paired_interval(rows([0.2, -0.2] * 5), "multi"))


def test_question_argument_is_read_from_schema():
    assert zero.question_argument({"properties": {"prompt": {"type": "string"}, "n": {"type": "integer"}}, "required": ["prompt"]}) == "prompt"
    with pytest.raises(SystemExit):
        zero.question_argument({"properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a", "b"]})


def test_config_matches_code():
    from ragpoc.settings import SLUG
    text = (ROOT / "config/repo-mind-light.yml").read_text()
    assert f"slug: {SLUG}\n" in text
    assert re.search(r"code_search:\n\s+enabled: false", text)
