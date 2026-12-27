# Results

| Questions | System | n | Recall | All needed issues found | Distinct issues in 10 chunks |
|---|---|---|---|---|---|
| lookup | Vector only | 17 | 88% | 88% | 6.2 |
| lookup | Vector + BM25 | 17 | 94% | 94% | 7.1 |
| lookup | Vector + BM25, small chunks | 17 | 88% | 88% | 3.8 |
| lookup | GraphRAG Zero | 17 | 82% | 82% | 7.6 |
| multi | Vector only | 17 | 25% | 6% | 5.2 |
| multi | Vector + BM25 | 17 | 38% | 18% | 6.3 |
| multi | Vector + BM25, small chunks | 17 | 38% | 12% | 5.0 |
| multi | GraphRAG Zero | 17 | 50% | 18% | 9.4 |

## GraphRAG Zero minus vector + BM25, recall

- **lookup:** -12 points (95% interval -35 to +12)
- **multi:** +12 points (95% interval -8 to +29)

**Decision:** Inconclusive. Keep vector RAG, because it is simpler.

The systems use different embedding models, so a gap may not come from the graph.

Against the small-chunk baseline, a check added after the first run, Zero's difference is -6 points (-24 to +12) on lookup and +12 points (-1 to +26) on multi.

Questions were written and checked by a model, not by a person.
