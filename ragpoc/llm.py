"""Models for the baseline, drafting and judging.

Two ways to run: any OpenAI-compatible endpoint (Ollama, OpenAI, ...), or, when
LLM_BACKEND=copilot, Copilot CLI for chat and a small local embedding model.
"""
import json
import os
import subprocess
import tempfile
import urllib.request

import numpy as np

from .settings import need


class EndpointLLM:
    def __init__(self):
        self.base = need("LLM_BASE_URL").rstrip("/")
        self.key = os.environ.get("LLM_API_KEY", "")

    def _post(self, path, body):
        request = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)

    def embed(self, texts, batch=32):
        vectors = []
        for i in range(0, len(texts), batch):
            data = self._post("/embeddings", {"model": need("EMBED_MODEL"), "input": texts[i:i + batch]})
            vectors += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        out = np.asarray(vectors, dtype=np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def chat(self, prompt, model=None):
        data = self._post("/chat/completions", {
            "model": model or need("CHAT_MODEL"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        })
        return data["choices"][0]["message"]["content"]


class CopilotLLM:
    def __init__(self):
        self.embedder = None

    def embed(self, texts):
        if self.embedder is None:
            from fastembed import TextEmbedding
            self.embedder = TextEmbedding(need("EMBED_MODEL"))
        out = np.asarray(list(self.embedder.embed(texts)), dtype=np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def chat(self, prompt, model=None):
        # Issue text is untrusted. The CLI gets no tools, no MCP servers, an
        # empty folder, and only the environment variables it needs.
        command = ["copilot", "--silent", "--no-color", "--no-auto-update", "--no-ask-user",
                   "--no-custom-instructions", "--disable-builtin-mcps", "--available-tools=",
                   "--model", model or need("CHAT_MODEL")]
        with tempfile.TemporaryDirectory() as folder:
            env = {"PATH": os.environ["PATH"], "HOME": folder, "COPILOT_GITHUB_TOKEN": need("COPILOT_GITHUB_TOKEN")}
            result = subprocess.run(command, input=prompt, capture_output=True, text=True,
                                    encoding="utf-8", timeout=600, cwd=folder, env=env)
        if result.returncode or not result.stdout.strip():
            raise SystemExit(f"Copilot failed: {(result.stderr or result.stdout).strip()[:1000]}")
        return result.stdout.strip()


def LLM():
    return CopilotLLM() if os.environ.get("LLM_BACKEND") == "copilot" else EndpointLLM()
