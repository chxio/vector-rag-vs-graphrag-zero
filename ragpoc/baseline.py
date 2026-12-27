"""The fair opponent: vector search + BM25, merged by reciprocal rank fusion."""
import math
import re
from collections import Counter, defaultdict

import numpy as np

PROMPT = """Answer the question using only the GitHub issues below.
Cite every issue you rely on as #number. If the issues do not answer it, say so.

{context}

Question: {question}"""


def tokenize(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        docs = [Counter(tokenize(t)) for t in texts]
        lengths = [sum(d.values()) for d in docs]
        average = sum(lengths) / max(len(docs), 1) or 1
        df = Counter(term for d in docs for term in d)
        self.size, self.postings = len(docs), defaultdict(list)
        for i, d in enumerate(docs):
            for term, tf in d.items():
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average))
                self.postings[term].append((i, score))

    def scores(self, query):
        out = np.zeros(self.size)
        for term in set(tokenize(query)):
            for i, score in self.postings.get(term, ()):
                out[i] += score
        return out


class Baseline:
    def __init__(self, chunks, vectors, llm, k=50, hybrid=True):
        self.chunks, self.vectors, self.llm, self.k = chunks, vectors, llm, k
        self.bm25 = BM25([c["text"] for c in chunks]) if hybrid else None

    def retrieve(self, question):
        dense = self.vectors @ self.llm.embed([question])[0]
        order = np.argsort(-dense, kind="stable")
        if self.bm25 is None:
            return [self.chunks[i] for i in order[:self.k]]
        fused = np.zeros(len(self.chunks))
        depth = self.k * 4
        fused[order[:depth]] += 1 / (60 + np.arange(1, len(order[:depth]) + 1))
        lexical = self.bm25.scores(question)
        ranked = [i for i in np.argsort(-lexical, kind="stable")[:depth] if lexical[i] > 0]
        for rank, i in enumerate(ranked, 1):
            fused[i] += 1 / (60 + rank)
        return [self.chunks[i] for i in np.argsort(-fused, kind="stable")[:self.k]]

    def ask(self, question):
        context = "\n\n---\n\n".join(c["text"] for c in self.retrieve(question))
        return self.llm.chat(PROMPT.format(context=context, question=question))
