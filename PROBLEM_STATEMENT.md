# Problem statement

## Problem

Maintainers and support teams search old issues to answer two kinds of question:

- **Lookup:** "Which setting controls retries?" One issue holds the answer.
- **Multi-issue:** "Why does indexing keep failing, and what fixed it?" The answer is spread over several issues.

Vector RAG finds text that resembles the question. That suits lookups, but it can miss evidence that is worded differently in other issues. GraphRAG addressed this at the price of LLM calls over the whole corpus. GraphRAG Zero claims connected retrieval with no generative LLM calls at index time. The published benchmark is Microsoft's own, on synthetic questions, and shows a four-point gain in global answer coverage (53.4% to 57.4%).

## Question

On one public repository's issues, does GraphRAG Zero give more complete answers to multi-issue questions than a well-built vector RAG, without getting worse at lookups?

## Users

| User | Need |
|---|---|
| Maintainer | Find related reports before triaging a new one |
| Support engineer | Explain a recurring failure and its known fixes |
| Coding agent | Get project history before changing code |

## Decision rule, fixed before the run

| Result | Decision |
|---|---|
| Multi-issue coverage gain has a 95% interval above zero, and lookup coverage falls by no more than 5 points | Recommend Zero for this use |
| Vector RAG is ahead on multi-issue questions | Keep vector RAG |
| Anything else | Inconclusive. Keep vector RAG, because it is simpler |

## Measures

- **Claim coverage:** share of approved claims the answer states, marked by a blind LLM judge
- **Issue recall and precision:** cited issue numbers against the approved ones, with no LLM involved
- **Time per question:** retrieval plus answer

## Out of scope

Pull requests, discussions, code search, private data, and employer data of any kind.
