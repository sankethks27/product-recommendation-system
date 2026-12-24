# Portfolio learning guide
## Skills practiced
Open-data provenance and licensing, pandas, reproducible sampling, global ordered holdout, sparse reader-item matrices, explicit vs implicit feedback, popularity baseline, cosine similarity, user/item neighborhood CF, truncated SVD, residual ALS, ranking metrics, cold-start, novelty and coverage, bootstrap evaluation, model selection/persistence, source-linked output.

## Work through the project
1. Confirm source zip and metadata; explain sample size and book work IDs.
2. Reproduce the sample and split; show why the later holdout is not a random interaction split and why it still cannot certify true chronological evaluation.
3. Compute sparse matrix density; explain missing stars vs observed low stars.
4. Calculate cosine and shrinkage manually from shared likes. Explain user-based vs item-based CF.
5. Reproduce seven ranking models and rank by validation nDCG@10.
6. Explain SVD reconstruction score vs true predicted rating. Compare popularity with personalization.
7. Inspect K=5,10,20 recall and precision; define hit rate, nDCG, MRR and catalog coverage.
8. Quantify cold-item reachable relevance and reader fallback; use all-positive recall rather than warm-only metrics for broader coverage.
9. Explain why bias baseline beats tested ALS for explicit stars. Do not confuse RMSE with ranking.
10. Run saved model for a real example reader, a cold reader and similar book; verify no previously-rated book repeats.
11. Interpret paired bootstrap uncertainty; write limitations and proposed modern evaluation.

## Resume example
Built a reproducible book-product collaborative-filtering recommender on a 280,960-rating sample of the 5.98M-record Goodbooks-10k dataset. Benchmarked seven ranking configurations using ordered validation and full-catalog evaluation; 64-factor SVD improved warm-reader hit rate@10 from 14.59% to 26.31% and unique recommended products from 42 to 822. Evaluated explicit rating prediction separately and documented cold-start and missing-feedback limitations.

## Interview questions
- What is explicit vs implicit feedback? Why isn't unobserved feedback a negative rating?
- Why is the user-item matrix sparse? Why use scipy sparse?
- How do cosine KNN and SVD recommend products? Why shrink co-likes?
- What is a good popularity baseline? Why avoid source lifetime counts?
- Why evaluate full catalog rather than sampled negatives?
- Define precision@K, recall@K, nDCG@K, hit rate, MRR.
- How do candidate availability and cold-start affect recall?
- Why is catalog coverage not the same as relevance or user satisfaction?
- Why might a bias predictor beat latent factors on explicit stars while SVD wins ranking?
- What data is missing for online sales/engagement conclusions?
