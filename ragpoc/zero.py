"""Retrieve with GraphRAG Zero through Repo Mind Light's MCP server."""
import json
import re
import time
import urllib.request

from mcp import Client

# Both steps need a chat model, and GitHub has retired the two the container accepts.
EXPECTED_FAILURES = {"query_rewrite", "answer_generation"}


def wait_ready(base, timeout=600):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/preload-status", timeout=5) as response:
                status = json.load(response)
            if status.get("ready"):
                return
            if status.get("state") in ("failed", "cancelled"):
                raise SystemExit(f"Repo Mind Light preload {status['state']}. See: docker compose logs zero")
        except OSError:
            pass
        time.sleep(2)
    raise SystemExit("Repo Mind Light is not ready. Is `docker compose up -d zero` running?")


def question_argument(schema):
    """The tool's argument name is undocumented, so read it from its schema."""
    properties = schema.get("properties", {})
    strings = [n for n, p in properties.items() if p.get("type") == "string"]
    required = [n for n in schema.get("required", []) if n in strings]
    for name in ("query", "question"):
        if name in strings:
            return name
    if len(required) == 1:
        return required[0]
    raise SystemExit(f"Cannot tell which argument holds the question: {list(properties)}")


def issues_in(text):
    """Issue number of each retrieved chunk, best first."""
    data = json.loads(text)
    problems = [d for d in data.get("diagnostics", []) if d.get("source") not in EXPECTED_FAILURES]
    if problems:
        raise SystemExit(f"Repo Mind Light reported a retrieval problem: {problems}")
    chunks = data["top_chunks"]
    if len(chunks) != data["chunk_count"]:
        raise SystemExit(f"Only {len(chunks)} of {data['chunk_count']} chunks are visible.")
    return [int(re.search(r"#issue:(\d+)$", c["reference"]).group(1)) for c in chunks]


async def retrieve_all(base, questions, on_result):
    async with Client(base + "/mcp", read_timeout_seconds=600) as client:
        tool = next((t for t in (await client.list_tools()).tools if t.name == "query"), None)
        if tool is None:
            raise SystemExit("The server has no `query` tool.")
        name = question_argument(tool.input_schema)
        for q in questions:
            result = await client.call_tool("query", {name: q["question"]})
            text = "\n".join(c.text for c in result.content if c.type == "text")
            if result.is_error:
                raise SystemExit(f"Repo Mind Light failed on {q['id']}: {text[:1000]}")
            on_result(q, issues_in(text))
