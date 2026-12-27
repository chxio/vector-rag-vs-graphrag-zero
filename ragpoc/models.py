"""Copilot CLI writes and checks questions. A small local model makes embeddings."""
import os
import subprocess
import tempfile

import numpy as np

from .settings import need

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class ModelError(Exception):
    pass


class Embedder:
    def __init__(self):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(EMBED_MODEL)

    def passages(self, texts):
        out = np.asarray(list(self.model.embed(texts)), dtype=np.float32)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def query(self, text):
        return self.passages([QUERY_PREFIX + text])[0]


def chat(prompt):
    # Issue text is untrusted. The CLI gets no tools, no MCP servers, an empty
    # folder, and only the environment variables it needs.
    command = ["copilot", "--silent", "--no-color", "--no-auto-update", "--no-ask-user",
               "--no-custom-instructions", "--disable-builtin-mcps", "--available-tools=",
               "--model", os.environ.get("CHAT_MODEL", "auto")]
    with tempfile.TemporaryDirectory() as folder:
        env = {"PATH": os.environ["PATH"], "HOME": folder, "COPILOT_GITHUB_TOKEN": need("COPILOT_GITHUB_TOKEN")}
        try:
            result = subprocess.run(command, input=prompt, capture_output=True, text=True,
                                    encoding="utf-8", timeout=300, cwd=folder, env=env)
        except subprocess.TimeoutExpired as error:
            raise ModelError("Copilot took longer than 5 minutes") from error
    if result.returncode or not result.stdout.strip():
        raise ModelError((result.stderr or result.stdout).strip()[:500] or "empty reply")
    return result.stdout.strip()
