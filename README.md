# Vector RAG vs GraphRAG Zero

Does Microsoft's GraphRAG Zero find scattered evidence better than a well-built vector RAG? This proof of concept tests both on the public issues of `microsoft/graphrag`.

<!-- results -->
## Result: no evidence that GraphRAG Zero is better here, so keep vector RAG

Share of the needed issues found in 10 chunks, round 3, December 2026:

| System | Lookup (50 questions) | Multi-issue (34 questions) |
|---|---|---|
| Vector only | 86% | 73% |
| **Vector + BM25** | **96%** | **77%** |
| Vector + BM25, small chunks | 84% | 67% |
| GraphRAG Zero | 84% | 70% |

Zero compared with vector + BM25:

| Round | Lookup | Multi-issue |
|---|---|---|
| 2 (19 lookup, 11 multi-issue) | +5 points (0 to +16) | -8 points (-23 to +9) |
| 3 (50 lookup, 34 multi-issue) | -12 points (-24 to -2) | -7 points (-16 to +1) |

Brackets show 95% intervals. By the rule set in advance, round 3 is formally inconclusive on multi-issue questions, because the interval still just includes zero. The simpler system stays either way.

**What stood out**

- Vector + BM25 had the best multi-issue recall in rounds 2 and 3.
- Zero covered more distinct issues in its 10 chunks in every round. That did not turn into better recall.
- **Round 1 was misleading.** It showed Zero 12 points ahead on multi-issue questions, but 15 of its 17 questions needed the same issue. Leaving that issue out, Zero was 7 points behind. Later rounds use a corrected question set.
- Round 3 aimed for 50 multi-issue questions and stopped at 34, because the repository ran out of unused linked issues.

Full reports: [round 1](results/round-1/report.md), [round 2](results/round-2/report.md), [round 3](results/round-3/report.md).
<!-- /results -->

[PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md) has the question and the decision rule.

## How it works

1. Fetch every issue and its comments.
2. Draft questions with one model call and check each with a second. Multi-issue questions come from issues that people linked to each other.
3. Give each system the same question and a budget of 10 chunks.
4. Count how many of the needed issues each one found.

| System | Finds evidence by |
|---|---|
| Vector only | Embedding similarity |
| Vector + BM25 | Embedding similarity and keywords, merged by rank |
| GraphRAG Zero | A graph derived from embeddings, inside GitHub Next's Repo Mind Light container |

## Run it

GitHub Actions does everything. Nothing is installed on your computer.

1. Create a [fine-grained token](https://github.com/settings/personal-access-tokens/new) on a personal account: public repositories only, plus the **Copilot Requests** account permission. Copilot Free is enough to run retrieval.
2. Save it under **Settings > Secrets and variables > Actions** as `COPILOT_GITHUB_TOKEN`.
3. Open **Actions > Benchmark > Run workflow**.

The report appears on the run's page. If `questions/questions.jsonl` exists it is reused; delete it to draft new questions. To correct the set by hand, edit that file and run again.

## Limits

- **Different embedding models.** Zero's container picks its own, and the baseline uses `bge-small-en-v1.5`. A gap may come from the models and not the graph.
- **A model wrote and checked the questions.** Review them by hand before relying on a result.
- **Needed issues may be incomplete.** Another issue could also answer a question, and finding it earns nothing. This affects every system.
- **Ten chunks is a small budget.** Microsoft's benchmark used 50. The container shows at most 10 chunks, so this is the largest budget that can be checked in full.
- **Zero runs without its query rewriting step,** which needs one of the retired chat models.
- **One repository, a small question set, no speed or answer-quality test.**
- GraphRAG Zero is proprietary. This repo calls the public container and contains none of its code. GitHub Next lists Repo Mind Light as completed and archived, so it may stop working.

## Sources

- [Microsoft Research: The evolution of GraphRAG](https://www.microsoft.com/en-us/research/story/the-evolution-of-graphrag-advancing-systems-and-evaluation-together/)
- [GitHub Next: Repo Mind Light](https://githubnext.com/projects/repo-mind-light/)
- [repo-mind-light-aw: configuration and container usage](https://github.com/githubnext/repo-mind-light-aw)
