# Problem statement

## Problem

Maintainers and support teams search old issues to answer two kinds of question:

- **Lookup:** "Which setting controls retries?" One issue holds the answer.
- **Multi-issue:** "Why does indexing keep failing, and what fixed it?" The answer is spread over several issues.

Vector RAG finds text that resembles the question. That suits lookups, but it can miss evidence that is worded differently in other issues. GraphRAG addressed this at the price of LLM calls over the whole corpus. GraphRAG Zero claims connected retrieval with no generative LLM calls at index time. The published benchmark is Microsoft's own, on synthetic questions, and shows a four-point gain in global answer coverage (53.4% to 57.4%).

## Question

On one public repository's issues, does GraphRAG Zero find more of the issues a multi-issue question needs than a well-built vector RAG, without getting worse at lookups?

## Users

| User | Need |
|---|---|
| Maintainer | Find related reports before triaging a new one |
| Support engineer | Explain a recurring failure and its known fixes |
| Coding agent | Get project history before changing code |

## Decision rule, fixed before the first results

| Result | Decision |
|---|---|
| Multi-issue recall gain has a 95% interval above zero, and lookup recall falls by no more than 5 points | Recommend Zero for this use |
| Multi-issue recall is lower, with a 95% interval below zero | Keep vector RAG |
| Anything else | Inconclusive. Keep vector RAG, because it is simpler |

## Measures

- **Recall:** share of the needed issues that appear in the 10 retrieved chunks
- **All needed issues found:** share of questions with nothing missing
- **Distinct issues:** how many different issues the 10 chunks cover

No model takes part in the scoring.

## Change of plan

The first plan compared written answers. Repo Mind Light accepts only two chat models, and GitHub has retired both, so it can no longer write answers. It still returns the chunks it retrieved. The measure therefore moved from answers to retrieval, before any comparison had been run.

## Second round

In round 1, 15 of the 17 multi-issue questions needed issue #657, the thread to which maintainers send every local-model problem. Zero's lead came from finding that one issue. Round 2 leaves out issues linked from more than three places and uses each issue at most once. The decision rule is unchanged.

## Third round

Round 2 had only 11 multi-issue questions, too few for a clear answer. Round 3 aims for 50 of each kind and uses no issue from rounds 1 and 2. The systems, settings and decision rule are unchanged.

## Out of scope

Answer quality, speed, pull requests, discussions, code search, private data, and employer data of any kind.
