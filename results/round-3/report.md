# Results

| Questions | System | n | Recall | All needed issues found | Distinct issues in 10 chunks |
|---|---|---|---|---|---|
| lookup | Vector only | 50 | 86% | 86% | 6.5 |
| lookup | Vector + BM25 | 50 | 96% | 96% | 6.9 |
| lookup | Vector + BM25, small chunks | 50 | 84% | 84% | 3.4 |
| lookup | GraphRAG Zero | 50 | 84% | 84% | 7.7 |
| multi | Vector only | 34 | 73% | 50% | 6.4 |
| multi | Vector + BM25 | 34 | 77% | 56% | 6.7 |
| multi | Vector + BM25, small chunks | 34 | 67% | 41% | 4.4 |
| multi | GraphRAG Zero | 34 | 70% | 44% | 8.6 |

## GraphRAG Zero minus vector + BM25, recall

- **lookup:** -12 points (95% interval -24 to -2)
- **multi:** -7 points (95% interval -16 to +1)

**Decision:** Inconclusive. Keep vector RAG, because it is simpler.

The systems use different embedding models, so a gap may not come from the graph.

Against the small-chunk baseline, a check added after the first run, Zero's difference is +0 points (-10 to +10) on lookup and +2 points (-8 to +12) on multi.

Questions were written and checked by a model, not by a person.
