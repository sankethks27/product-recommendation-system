# Phase 21 • Project 12 — Product Recommendation System

## Project Results

### Product Recommendation System

![Recommendation Dashboard](reports/product_recommendation_overview.png)

## Streamlit Live Application

https://otwaxnzjksxvxexggcpnd9.streamlit.app/

**Real book-product ratings | Python | Collaborative Filtering | SVD | Matrix Factorization**

Build and evaluate an offline recommender that ranks previously unrated books based on historical explicit reader ratings. A second independent model estimates stars. Books are the product domain; reader preferences are not verified customer purchases.

## Quick start (Windows PowerShell)
Download and extract the ZIP. Open PowerShell inside Product_Recommendation_System_Project_12. Use Python 3.12.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```
Open notebooks/Product_Recommendation_System.ipynb and Run → Run All Cells. Calling the environment's Python directly avoids common “jupyter is not recognized”/activation issues. No data download, API key or account is required. The supplied executed HTML opens in a browser without Python or Jupyter. Dependency installation may require Internet. Linux builder executed notebook cells in-process via IPython; native Windows/kernel launch was not independently tested.

### Reproduce and get recommendations
```powershell
.\.venv\Scripts\python.exe run_project.py
.\.venv\Scripts\python.exe -m src.predict
.\.venv\Scripts\python.exe -m src.predict --user-id 27 --k 10
.\.venv\Scripts\python.exe -m src.predict --user-id 3873 --k 10
.\.venv\Scripts\python.exe -m src.predict --similar-book-id 1 --k 10
.\.venv\Scripts\python.exe -m src.predict --rating-user 27 --rating-book 20
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.build_notebook --execute
```
User 27 is an actual earlier-known example reader; 3873 is an actual later reader unknown to the final history (popularity fallback). Book 1 is a real catalog title. Use optional --output path.csv. Scores are relative ranking values, not predicted ratings or purchase probabilities; rating predictions use a separate model. Joblib can execute code: load only trusted files from this package. macOS/Linux: use python3.12 -m venv .venv and .venv/bin/python.

## Source and sample
Zygmunt Zając, [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) (2017), CC BY-SA 4.0. Original FULL ratings.zip (5,976,479 ratings, 53,424 readers, 10,000 book works) and full original books.csv included, unchanged. This project uses all 280,960 actual ratings for a deterministic uniform sample of 2,500 reader IDs. The laptop-friendly sample has 9,983 rated books. Every original source rating remains available within the included archive. Source is time-sorted according to publisher but has no explicit timestamps.

| Split | Sample rating records |
|---|---:|
| Earlier 70% of global source rows (train) | 197,436 |
| Middle 15% (validation) | 40,912 |
| Later 15% (test) | 42,612 |
| Total | 280,960 |

The exact sample split sizes differ from percentages because source rows are cut globally and sample readers' activity varies over the source order. Split 1 and 2 cutoffs are 4,183,535 and 5,080,007 original source rows. No synthetic ratings, missing ratings or repeated reader/book pairs in full source. Sample matrix sparsity 98.87%.

## Results
7 ranking configurations compared by validation warm-reachable nDCG@10; **TruncatedSVD (64 factors)** selected with nDCG .05309. Refit train+validation and test on 9,616 earlier-known book catalog. Ignore already-rated books; observed rating >=4 defines relevant. 1,220 warm readers have prior positives and later reachable positive(s); average 9,530 candidate books per reader.
| Warm test metric @10 | Earlier popularity | 64-factor SVD |
|---|---:|---:|
| Precision | 3.63% | 4.53% |
| Recall (reachable positives) | 2.04% | 3.32% |
| nDCG | .04038 | .05368 |
| Hit rate (≥1 matched book) | 14.59% | 26.31% |
| MRR | .07286 | .10762 |
| Unique recommended products | 42 | 822 |
| Catalog coverage | .44% | 8.55% |

The ranking improvement is notable, but absolute retrieval is low. Unobserved items are not known negatives, and no click/revenue impact can be inferred. All-positive test cohort has 1,371 readers, 29,243 later liked books, with 26,562 reachable (2,681 cold-book likes inaccessible). Its recall including cold-book relevance is 2.96% @10. 127 cold readers with reachable likes get popularity; not personalized. Conditional warm ranking metrics should not be generalized.

Explicit rating prediction compares a regularized bias baseline and ALS 12/24 factors by validation warm RMSE. **Bias baseline selects best** (validation RMSE .8752). Test warm RMSE .8620 stars, MAE .6774; all test RMSE .8811 stars, MAE .6925. Do not use ranking scores as star predictions.

## Complete project contents
- data/original: entire original ratings archive, books.csv, original license/readme, actual sample with original source-row lineage.
- data/processed: all sample splits, sampled reader IDs, display catalog and sample with splits.
- data/source_manifest.json and ATTRIBUTION: source URLs, checksums, license and modifications.
- notebooks: executed notebook and instructional cells.
- src: reproducible preparation, user/item cosine KNN, SVD ranking, popularity, biased ALS, ranking and star metrics, CLI, plot and notebook builder.
- models: selected ranker, selected rating predictor, digest/version metadata.
- reports: executed HTML, all validation ranking lists/user metrics, test selected and popularity rankings, star predictions, cold-start cases, example recommendations, 13 detailed charts and dashboard, test results.
- tests: automated provenance, split, metric, cold-start and saved model checks.
- DATA_DICTIONARY, METHODOLOGY, LEARNING_AND_PORTFOLIO: definitions, explanation and study plan.

## License and limitations
Source data and adaptations of the database are attributed under CC BY-SA 4.0 (data/ATTRIBUTION.md). ZIP contains required rating archive and catalog, not unrelated tags/to-read files that are not used. Historic Goodbooks-10k ratings, not purchase transactions; works may aggregate editions, and product availability is not known. Missing feedback is not dislike; full source is already a selection of popular books, and model sample is selected readers. Exact times unavailable. Cold readers use popularity; cold products cannot be ranked until observed. No price, purchase propensity, sales lift, demographic fairness or live performance claims. Modern deployment would need lawful current data, real time/exposure logs, updated catalog, independent evaluation and user controls.
