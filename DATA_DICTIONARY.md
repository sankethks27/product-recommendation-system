# Data dictionary — goodbooks-10k
## Original source ratings.zip (ratings.csv)
| Field | Definition |
|---|---|
| user_id | An integer anonymized reader ID; not identity or verified buyer. 1–53,424 in full source. |
| book_id | Source book-work index 1–10,000, joins to books.csv book_id. Editions may be aggregated. |
| rating | Actual observed explicit integer stars, 1 through 5. Not purchase count or implicit click. |

The original release CSV is reportedly sorted by time but has no date/time column. Source rows are preserved; no fake timestamps added.

## Original books.csv (all 23 fields; full file bundled)
| Field | Definition/use |
|---|---|
| book_id | Source join key, book work. |
| goodreads_book_id | Goodreads edition ID. |
| best_book_id | Representative edition ID. |
| work_id | Goodreads aggregated work ID. |
| books_count | Number of books/editions in work per source. |
| isbn, isbn13 | Source book ISBN strings, may be missing. |
| authors | Source author names, display only. |
| original_publication_year | Source known original publication year, sometimes missing. |
| original_title | Original title, may be missing. |
| title | Source display title, not invented. |
| language_code | Source language code, sometimes missing. |
| average_rating | Lifetime source aggregate; **NOT used** for prediction (could include later data). |
| ratings_count, work_ratings_count, work_text_reviews_count | Lifetime source counts, **NOT used** for prediction. |
| ratings_1, ratings_2, ratings_3, ratings_4, ratings_5 | Source distribution by star, **NOT used** for prediction. |
| image_url, small_image_url | Source image URLs, bundled unchanged but not fetched. |

Display catalog: book_id, title, authors, original_publication_year, language_code; only book ID and title/author used when presenting ranked results.

## Derived files
- source_row: original one-based source CSV data row, no header. Sample drawn by user IDs; source_row and 3 original values allow exact provenance.
- split: train / validation / test from global source-row cutoffs 4,183,535 and 5,080,007; approximate chronological order, not real dates.
- is_relevant: 1 if rating >=4, else 0. A missing rating is unknown, not confirmed negative.
- earlier_seen: earlier-rated books excluded from ranking; positive matrix contains prior 4–5 star books only.
- recommendation_score / score: model relative ranking value; popularity count, cosine likelihood proxy or SVD reconstruction; NOT an estimated star probability, sales or click probability.
- rank: 1-based position among earlier-known unseen books. Tie-break by prior likes then book_id.
- method: svd, user, item, popularity, popularity_fallback; cold reader with no earlier positives gets popularity. No unknown book recommendations.
- hit_relevant: whether recommended item is in later reachable observed positives (evaluation only).
- prior_likes, prior_rated, candidate_count: earlier history count and earlier-known unseen candidate count.
- all_relevant: count of later observed 4–5 star books; reachable_relevant excludes cold books; unreachable_relevant difference.
- precision@K: hits/K; recall@K: hits/reachable; recall_all@K: hits/all relevant, including cold books; nDCG: DCG/ideal DCG; hit_rate@K: any hit; MRR@K: reciprocal first hit rank, 0 if no hit.
- cohort: warm = known reader with prior positive; cold_reader = no earlier reader; known_no_likes = known but zero positive. In star prediction, warm = known reader and known book; cold_reader/cold_book/both_cold indicate missing history entities.
- catalog_coverage: fraction of earlier-known catalog recommended at least once to specified cohort; mean_novelty_bits: average smoothed self-information of recommended items by training positive popularity.
- predicted_rating / prediction: separate bias/ALS estimate on 1–5 star scale; error = predicted minus observed.
- RMSE: sqrt(mean squared star error); MAE: mean absolute star error.
- paired bootstrap: SVD minus popularity user-macro metrics difference and illustrative within-cohort 95% interval.

## Data license
Original and adapted data under CC BY-SA 4.0; author and URLs in data/ATTRIBUTION.md and source_manifest.json. No invented records, dates, products or rating labels.
