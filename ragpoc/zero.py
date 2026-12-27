"""Ask GraphRAG Zero through Repo Mind Light's MCP server."""
import json
import time
import urllib.request

from mcp import Client

SUFFIX = "\n\nCite every issue you rely on as #number."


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


async def ask_all(base, questions, on_answer):
    async with Client(base + "/mcp", read_timeout_seconds=600) as client:
        tool = next((t for t in (await client.list_tools()).tools if t.name == "query"), None)
        if tool is None:
            raise SystemExit("The server has no `query` tool.")
        name = question_argument(tool.input_schema)
        for q in questions:
            started = time.perf_counter()
            result = await client.call_tool("query", {name: q["question"] + SUFFIX})
            seconds = time.perf_counter() - started
            text = "\n".join(c.text for c in result.content if c.type == "text")
            if result.is_error:
                raise SystemExit(f"Repo Mind Light failed on {q['id']}: {text}")
            on_answer(q, text, seconds)


def outline(text):
    """Shape of a reply: keys, list lengths and one sample item, without long text."""
    try:
        data = json.loads(text)
    except ValueError:
        return text[:1500]
    lines = []
    for key, value in data.items():
        if isinstance(value, list):
            lines.append(f"{key}: list of {len(value)}")
            if value and isinstance(value[0], dict):
                lines.append("  sample: " + json.dumps({k: str(v)[:80] for k, v in value[0].items()}))
            if key == "top_chunks":
                lines.append("  references: " + ", ".join(str(c.get("reference")) for c in value))
        else:
            lines.append(f"{key}: {str(value)[:200]}")
    return "\n".join(lines)
