# Vector RAG vs GraphRAG Zero

Does Microsoft's GraphRAG Zero answer multi-issue questions better than a well-built vector RAG? This proof of concept tests both on the public issues of `microsoft/graphrag`.

**Status:** the pipeline is built and passes its tests on invented data. It has not yet been run on real issues, so there are no results to report.

Read [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md) for the question and the decision rule.

## How it works

| | Vector RAG | GraphRAG Zero |
|---|---|---|
| Runs as | Python in this repo | GitHub Next's Repo Mind Light container |
| Finds evidence by | Vector search + BM25, merged by rank | A graph derived from embeddings |
| Models | Any OpenAI-compatible endpoint, such as Ollama | Chosen by the container, through Copilot |

Both read the same issues and get the same questions. Code search is switched off for Zero, because the baseline has none.

## Run it in the cloud (one click)

GitHub Actions does everything, and nothing is installed on your computer.

1. Create a [fine-grained token](https://github.com/settings/personal-access-tokens/new) on your personal account: public repositories only, plus the **Copilot Requests** account permission.
2. Save it in this repo under **Settings > Secrets and variables > Actions** as `COPILOT_GITHUB_TOKEN`.
3. Open **Actions > Benchmark > Run workflow**.

The report appears on the run's page. The default is a trial with up to 5 questions of each kind. It makes about 50 Copilot calls plus Zero's own, and these count against your Copilot allowance.

In the cloud run, a model checks the questions and the same model answers and judges. Review the questions by hand before you publish a claim.

## Run it on your computer

You need:

- Python 3.11 or later, and Docker
- A GitHub token that can read public repositories
- A GitHub user token with Copilot access, which Repo Mind Light uses for its models
- Ollama or another OpenAI-compatible endpoint, with an embedding and a chat model

```
pip install -r requirements.txt
cp .env.example .env            # then fill it in

python -m ragpoc fetch          # download the issues
python -m ragpoc index          # build the vector index
python -m ragpoc draft          # draft 20 lookup and 20 multi-issue questions
```

Now open `questions/questions.jsonl`. Check each question, claim and issue number against GitHub, fix mistakes, and set `"approved": true` on the good ones. Only approved questions are used. To let a model do this instead, run `python -m ragpoc check`.

```
mkdir .index-store              # on Linux, also: chmod a+rwX .index-store
docker compose run --rm index   # build Zero's index, same day as fetch
docker compose up -d zero

python -m ragpoc run vector
python -m ragpoc run zero
python -m ragpoc score          # writes results/report.md
docker compose down
```

`python -m ragpoc run vector --dense-only` drops BM25 and overwrites the vector answers. Tests: `python -m pytest`.

## What this can and cannot show

- **It compares whole products.** Zero's container picks its own embedding model and writes its own answers, so a gap may come from the models and not the graph. For a closer match, use the same answer model on both sides (`chat_model` in `config/repo-mind-light.yml` and `CHAT_MODEL` in `.env`).
- **It cannot measure chunk precision for Zero,** because the container returns an answer and not the chunks behind it.
- **The judge is an LLM.** Use a stronger model than the answer model, and read a sample of its verdicts.
- **Forty questions is a small set.** Expect "inconclusive" unless the difference is large.
- **Question groups come from links people wrote between issues,** not from embeddings, so the set does not favour either system.
- GraphRAG Zero's implementation is proprietary. This repo calls the public container and contains none of its code. GitHub Next lists Repo Mind Light as completed and archived, so it may stop working.

## Sources

- [Microsoft Research: The evolution of GraphRAG](https://www.microsoft.com/en-us/research/story/the-evolution-of-graphrag-advancing-systems-and-evaluation-together/)
- [GitHub Next: Repo Mind Light](https://githubnext.com/projects/repo-mind-light/)
- [repo-mind-light-aw: configuration and container usage](https://github.com/githubnext/repo-mind-light-aw)
