# Product recommendation findings
## Source and holdout
Full real Goodbooks-10k ratings source: 5,976,479 ratings, 53,424 readers, 10,000 book works. Uniform 2,500-reader sample retains 280,960 ratings, 9,983 books, 98.87% sparsity. Global row-ordered train 197,436 / validation 40,912 / test 42,612. Row order is publisher-reported chronology without explicit dates. The final ranker knows 9,616 books and 2,373 history readers; not all source products are rankable.

## Ranking
Validation warm nDCG@10: SVD64 .05309, SVD32 .05023, item KNN40 .04511, user KNN60 .04353, item KNN80 .04318, user KNN30 .04317, popularity .02695. Select SVD64 independent of test.

On 1,220 warm reachable test readers (mean ~9,530 candidates), 64-factor SVD vs popularity:
- Precision@10 .04533 vs .03631; Recall@10 .03316 vs .02043; nDCG@10 .05368 vs .04038; hit rate .26311 vs .14590; MRR .10762 vs .07286.
- Hit rate improves by 11.72 percentage points; absolute recall remains 3.32%. Measured against later observed highly rated *reachable* books, not all user interests.
- 822 distinct books recommended vs 42; catalog coverage 8.55% vs .44%; novelty 10.11 vs 8.28 bits (training-count-based, not user satisfaction).
- At K20 SVD warm hit rate 38.93%, recall 6.23%; larger lists need more user attention.
- SVD minus popularity mean nDCG@10 +.01331, illustrative paired 95% interval [.00479,.02074] from 1000-reader bootstrap. Recall difference +.01273 [.00670,.01866]; precision +.00902 [.00139,.01681]. Fixed model and cohort; not external inference.
- All-positive test: 1,371 readers, 29,243 later observed likes, 26,562 reachable (2,681 cold-item positives cannot be ranked). Recall_all@10 .02965. All-reachable includes 1,348 readers. Cold reachable readers (127) get popularity, no personalization. Do not interpret different cohort metric levels as causal because later histories/like counts differ.

## Explicit stars
Validation warm RMSE bias .87522, ALS24 .92822, ALS12 .95138. Select regularized bias; no selection on test. Test warm RMSE .86199, MAE .67740 (25,369 known-reader/book ratings); all RMSE .88106, MAE .69245 (42,612 ratings). Cold-book RMSE .86634, cold-reader .91915, both cold .90538. Rating prediction is distinct from SVD ranking.

## Product examples
Actual reader 27: highest-ranked unseen works include Mockingjay, A Storm of Swords and A Dance with Dragons. Actual test reader 3873 has no previous rating history and receives past-popularity recommendations. Similar-item example uses shared earlier 4–5 star likers for The Hunger Games. See CSVs for exact scores and author/title metadata; no actual reading/purchase decision inferred.

## Limitations
Historic reader ratings are not verified purchases, impressions, clicks or current inventory. Source focuses on popular books and represents work-level IDs; sampled readers may not generalize. Sparse missing feedback is not known negative. Publisher says rows are time-ordered but no dates. No benefit to actual sales, click-through, satisfaction or demographic fairness is proven. Unknown books unavailable from collaborative history alone; real deployment needs contemporary catalog, lawful event data, temporal and external validation, cold-item exploration, feedback and monitoring.
