# Results

| Questions | System | n | Recall | All needed issues found | Distinct issues in 10 chunks |
|---|---|---|---|---|---|
| lookup | Vector only | 19 | 95% | 95% | 7.1 |
| lookup | Vector + BM25 | 19 | 95% | 95% | 6.7 |
| lookup | Vector + BM25, small chunks | 19 | 95% | 95% | 3.7 |
| lookup | GraphRAG Zero | 19 | 100% | 100% | 7.8 |
| multi | Vector only | 11 | 59% | 27% | 5.0 |
| multi | Vector + BM25 | 11 | 82% | 64% | 6.2 |
| multi | Vector + BM25, small chunks | 11 | 65% | 27% | 3.7 |
| multi | GraphRAG Zero | 11 | 74% | 55% | 7.9 |

## GraphRAG Zero minus vector + BM25, recall

- **lookup:** +5 points (95% interval +0 to +16)
- **multi:** -8 points (95% interval -23 to +9)

**Decision:** Inconclusive. Keep vector RAG, because it is simpler.

The systems use different embedding models, so a gap may not come from the graph.

Against the small-chunk baseline, a check added after the first run, Zero's difference is +5 points (+0 to +16) on lookup and +9 points (-9 to +27) on multi.

Questions were written and checked by a model, not by a person.
