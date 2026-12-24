"""Create, execute and export the project notebook with genuine outputs."""
import argparse,os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from .prepare import ROOT

def create_notebook():
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[
md("""# Project 12 — Product Recommendation System
## Real book-product ratings • Collaborative filtering • SVD • Ranking and rating prediction

**Research question:** Can earlier reader preferences retrieve books that the same readers later rate highly, while recommending a broader catalog than a popularity baseline?

Source: Zygmunt Zając's [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) (2017), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original release ratings ZIP and full product catalog are bundled. These are real historical reader ratings for books; a book is the product in this project. Ratings are not confirmed purchases or sales. The full source includes 5,976,479 ratings, 53,424 readers, 10,000 books. For laptop-friendly modeling, select 2,500 reader IDs deterministically and keep every actual rating of those readers. No fabricated ratings or products.

Two tasks are evaluated separately: **top-K ranking of previously unrated products**, and **prediction of observed explicit stars**. Ranking scores are not stars, purchase probabilities, inventory or revenue predictions."""),
md("""## 1. Environment and root
Run this notebook from the extracted project or notebooks folder. All analysis artifacts regenerate from the bundled source without a data download."""),
code("""from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from IPython.display import display,Image,Markdown
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/prepare.py').exists())
sys.path.insert(0,str(root))
from src.prepare import prepare, USER, ITEM, RATING, ROW, LIKE
from src.model import History,fit_and_save,dcg
from src.predict import load_models,make_examples,recommend_products,similar_books
from src.visualize import main as make_charts
def report(n):return pd.read_csv(root/'reports'/n)
def chart(n):display(Image(filename=str(root/'reports/figures'/n),width=1050))
print('Python',sys.version.split()[0])
print('Source: original goodbooks-10k ratings.zip and books.csv')"""),
md("""## 2. Provenance, source integrity and sample
The original rating file contains user_id, book_id and rating (1–5). The source book_id represents an aggregated work with editions, not necessarily a particular retail SKU. Catalog metadata contains title/author/year and lifetime aggregates; use only title and author for display and never use lifetime aggregate rating/count as a feature. Add one-based source row lineage. Draw 2,500 distinct reader IDs using seed 42 uniformly without replacement; keep every source rating of the selected readers. This sampling reduces volume but does not create synthetic ratings or claim representativeness. Verify source shape and uniqueness."""),
code("""sample,train,val,test,catalog,quality=prepare()
display(pd.Series(quality).to_frame('value'))
display(sample.head(10))
display(catalog[[ITEM,'title','authors']].head(10))
display(report('rating_distribution.csv'))
assert not sample.duplicated([USER,ITEM]).any()
assert sample[RATING].between(1,5).all()
assert len(sample)==len(train)+len(val)+len(test)
print('Reader–book pairs unique; no fabricated records.')"""),
md("""## 3. Split by publisher-reported source row order
The publisher says ratings are time-sorted, but no timestamp is included. Use global source row cutoffs at 70% and 85% of the original source, *then* apply to sampled readers. Train for analysis/model selection on earlier rows; select on middle validation rows; refit on train+validation; make final predictions on later test. This is a global row-order proxy, not verified calendar or event time. Some readers and books first appear after each cutoff. Rank only books observed in earlier training history and exclude all earlier-rated books for each reader (even those rated 1–3). No future metadata aggregates or held-out ratings inform scores."""),
code("""display(report('split_summary.csv').round(4))
assert train[ROW].max()<val[ROW].min() and val[ROW].max()<test[ROW].min()
print('Training/validation/test records:',len(train),len(val),len(test))
print('Final history:',len(train)+len(val),'earlier observations')"""),
md("""## 4. Explore observed rating patterns and sparse matrices
Explore train-only behavior: ratings skew high, users and products have uneven activity, many cells unobserved. A missing rating is not a known dislike. Use the earlier sparse matrix of observed stars and a binary positive-feedback matrix (observed ratings ≥4). Positive feedback is a practical explicit-to-implicit conversion and ignores differences between 4 vs 5; low-rated items are excluded from likes but still tracked as already seen."""),
code("""h=History(train)
print('Training observed matrix shape:',h.ui.shape,'nonzero observed ratings:',h.ui.nnz)
print('Training binary positive matrix shape:',h.positive.shape,'observed likes:',h.positive.nnz)
print('Training matrix sparsity:',1-h.ui.nnz/np.prod(h.ui.shape))
display(report('training_reader_activity.csv')[['ratings','mean_rating','likes']].describe().round(3))
display(report('training_book_popularity.csv').sort_values('likes',ascending=False)[[ITEM,'title','likes','ratings','mean_rating']].head(10).round(3))"""),
md("""## 5. Collaborative filtering methods
**Popularity:** rank by prior count of ratings >=4, not source lifetime counts.
**User-based KNN:** calculate cosine similarity between binary positive user vectors; shrink similarity by overlap/(overlap+10), exclude the reader itself, retain top 30 or 60 neighbors. Score candidates by normalized weighted neighbor likes.
**Item-based KNN:** compute item-to-item cosine from shared earlier likers, shrink by shared-liker count/(count+10), keep top 40 or 80 related items per item, aggregate similarities across the reader's liked items.
**TruncatedSVD:** factorize sparse observed positive matrix P approximately into U_k Σ_k V_kᵀ (32 or 64 components). Rank by reconstructed positive score; missing entries are represented as zero in this approximation, not genuine negatives. No use of future/book lifetime popularity aggregates.
For any personalized method without prior positive signal, use popularity fallback. For all, exclude prior rated products, break equal scores by earlier positive count and then numeric book ID.

A separate star-prediction task fits regularized global/user/item bias (shrinkage 10) and two residual-factor ALS configurations. ALS alternates ridge least-squares updates on observed-rating residuals only; use fixed earlier bias, 12 or 24 factors and six iterations. Clip estimates to [1,5]; cold IDs use available biases/global mean. Score ranking and star prediction are separate."""),
code("""# Inspect actual shared-like cosine using two training books.
first,second=h.items[:2]
a=h.positive.getcol(h.it[int(first)]);b=h.positive.getcol(h.it[int(second)])
shared=float(a.multiply(b).sum());den=np.sqrt(float(a.sum())*float(b.sum()))
cos=shared/den if den else 0
display(pd.DataFrame([{'book_1':first,'book_2':second,'shared_likers':shared,'cosine':cos,'shrunk_cosine':cos*shared/(shared+10)}]))
print('Training known products:',len(h.items),'Training readers:',len(h.users))"""),
md("""## 6. Evaluation protocol: full catalog, not sampled negatives
For a later reader, relevant = distinct books rated 4–5 in that holdout period. Reachable relevant = such books that were in the earlier-known catalog and not earlier rated. Score every earlier-known unseen product; no random negative sampling. Keep K=5,10,20.
- Precision@K = hits/K; recall@K = hits/reachable relevant count; recall_all@K includes unavailable cold-item likes in denominator.
- nDCG@K = discounted cumulative hit gain (1/log2(rank+1)) divided by ideal discounted gain for min(K, reachable relevant). MRR = reciprocal rank of first hit or 0; hit rate = fraction of readers with one or more hits.
- Report macro-average per reader; cold products and unknown true interests remain unobservable.
- Warm reachable cohort = earlier reader with at least one prior 4–5 star rating and one later reachable positive. All reachable includes cold readers with reachable positives; all positive includes later positive readers with no reachable book. For the latter, reachable-denominator recall/nDCG are undefined and averaged only across readers with defined values, while recall_all, precision, hit rate and MRR count zero-hit readers.
- Catalog coverage = unique books shown across evaluated users / earlier-known catalog. Novelty = mean smoothed self-information -log2((earlier positive count+1)/(sum positive counts+catalog size)); not a measure of real discovery satisfaction.
- Explicit rating prediction: RMSE and MAE separately, warm and cold cohorts. Ranking selection maximizes warm validation nDCG@10; explicit prediction selection minimizes warm validation RMSE; tie alphabetical. Neither choice uses test."""),
code("""# Train seven ranking and three explicit-star configurations and evaluate frozen selections.
comparison,valrank,testrank,valstars,teststars,metrics=fit_and_save(train,val,test,catalog)
make_charts()
display(comparison[['model','readers','precision','recall','ndcg','hit_rate','catalog_coverage','selected']].round(5))
display(valstars[valstars.cohort=='warm'].round(5))
chart('01_source_sample_ordered_split.png')
chart('02_rating_distribution.png')
chart('03_training_activity_distributions.png')
chart('04_sparse_rating_matrix.png')
chart('05_training_popular_books.png')
chart('06_validation_ranking_models.png')"""),
md("""## 7. Frozen test ranking evaluation
Rank 9,616 books known in final earlier history, excluding already-rated books per reader. The warm-reachable test contains 1,220 readers; average candidate count ~9,530. Compare held-out ranking of selected SVD with nonpersonalized popularity. Accuracy is not the primary metric for a recommendation ranking; low absolute retrieval is informative when there are thousands of candidates and sparse feedback. No claim of clicks, purchases, revenue or causal improvement."""),
code("""display(testrank[(testrank.cohort=='warm_reachable')&(testrank.k==10)].round(5))
display(testrank[testrank.cohort=='warm_reachable'][['model','k','readers','precision','recall','ndcg','hit_rate','catalog_coverage']].round(5))
chart('07_holdout_top10_metrics.png')
chart('08_holdout_topk_curves.png')
chart('09_holdout_coverage_novelty.png')"""),
md("""## 8. New readers and books: cold-start diagnostics
New users receive earlier popularity; existing users with no >=4 star history also fall back. New books absent from earlier ratings are unreachable (not sampled as negatives or silently counted as known). Quantify all-positive reader retrieval and cold reader subgroup; conditional warm results are not population-wide. Cohorts have different numbers of observed later likes so compare model vs baseline within cohort rather than interpreting cross-cohort metric differences causally."""),
code("""display(testrank[(testrank.model==metrics['selected_ranking_model'])&(testrank.k==10)][['cohort','readers','all_relevant','reachable_relevant','precision','recall','recall_all','ndcg','hit_rate']].round(5))
display(report('split_summary.csv')[['split','ratings','cold_reader_ratings','cold_book_ratings','unreachable_likes']])
chart('10_cold_book_reachability.png')"""),
md("""## 9. Separate explicit-star prediction evaluation
Modeling rankings is not the same as predicting future star values. In this setting the regularized bias baseline has lower validation RMSE than the tested biased ALS variants, so it is selected for rating prediction even though SVD wins the ranking task. Do not replace the selected model using test results. Compare warm, cold book, cold reader, and both-cold cohorts and all ratings."""),
code("""display(valstars[valstars.cohort=='warm'].round(5))
display(teststars.round(5))
chart('11_validation_rating_models.png')
chart('12_holdout_rating_errors.png')"""),
md("""## 10. Uncertainty of ranking gain
Resample paired warm test reader metric differences with replacement (1,000 deterministic replicates) to obtain illustrative 95% percentile intervals. These describe fixed-history/model performance on these users and do not account for selection of sample readers, training variability, missing exposure feedback or future domain shift."""),
code("""display(report('paired_bootstrap_intervals.csv').round(5))
chart('13_paired_ranking_intervals.png')"""),
md("""## 11. Reuse saved models and show actual product names
Both joblib files are trusted project artifacts with verified digest/version metadata. Choose the lowest-ID actual held-out reader with ≥10 earlier likes and lowest-ID actual cold reader for predeclared examples; selection is not based on test ranking hits. Display prior history, top recommended products excluding seen products, a cold-reader popularity example, similar books computed from earlier co-likes and predicted ratings for the earliest ten actual holdout rows. Titles and authors are source metadata, not invented names. Rank score is a relative reconstruction value or popularity count, not an estimated rating or probability."""),
code("""ranker,rating,meta=load_models()
examples,hist,similar,stars=make_examples(ranker,rating,catalog)
display(hist[[USER,ITEM,'title','authors',RATING]])
display(examples[[USER,'rank',ITEM,'title','authors','method','recommendation_score']].round(4))
display(similar.round(4))
display(stars.round(4))
stored=pd.read_csv(root/'reports/test_ranked_products.csv.gz')
for uid,g in examples.groupby(USER):
    earlier=ranker.h.seen(uid);assert set(g[ITEM]).isdisjoint(set(ranker.h.items[earlier]))
    p=stored[(stored.model==metrics['selected_ranking_model'])&(stored.user_id==uid)].sort_values('rank').head(10)
    if len(p):
        np.testing.assert_array_equal(g.sort_values('rank')[ITEM],p[ITEM])
        np.testing.assert_allclose(g.sort_values('rank').recommendation_score,p.score,atol=1e-8)
print('Example recommendations exclude earlier-rated books and match saved test ranking where evaluated.')"""),
md("""## 12. Executive summary and reconciliation"""),
code("""d=metrics['test_warm_ranking'];p=metrics['test_warm_popularity'];r=metrics['test_warm_rating']
display(Markdown(f'''
- Real source: **{quality['source_ratings']:,}** ratings and **{quality['source_books']:,}** book products; model sample **{quality['sample_ratings']:,}** ratings from **{quality['sample_readers']:,}** actual readers.
- Ranking winner: **{metrics['selected_ranking_model']}**; later warm-reader **nDCG@10 {d['ndcg']:.4f}**, **recall@10 {d['recall']:.2%}**, **hit rate@10 {d['hit_rate']:.2%}**.
- Popularity hit rate **{p['hit_rate']:.2%}**, nDCG@10 **{p['ndcg']:.4f}**. Unique books shown **{p['unique_recommended_books']} → {d['unique_recommended_books']}**.
- Separate explicit-star winner: **{metrics['selected_rating_model']}**; warm test RMSE **{r['rmse']:.4f} stars**, MAE **{r['mae']:.4f} stars**.
- Absolute recall is still low; do not interpret offline ranking as a purchase, satisfaction or revenue metric.
'''))
display(Image(filename=str(root/'reports/product_recommendation_overview.png'),width=1100))
assert len(sample)==280960 and len(test)==42612
assert quality['source_ratings']==5976479 and quality['source_duplicate_reader_book_pairs']==0
assert comparison.selected.sum()==1
assert d['readers']==p['readers']==1220
assert d['ndcg']>p['ndcg']
assert len(examples)==20 and len(stars)==10
print('Notebook reconciliation checks: PASS')"""),
md("""## 13. Limitations and portfolio extensions
- Book reader ratings, not verified purchases or product inventory. Work IDs may aggregate editions. Popularity-biased catalog and selected readers; no product prices, clicks, exposure impressions, revenue or demographic attributes used.
- Publisher-reported time order is a proxy; no timestamp or exact date is available. Random reader sample preserves their complete history but selection is not representative of all markets. Full ranking excludes history-unknown products and masks earlier observations only. Unobserved ratings are not known dislikes.
- High relevance threshold is a design choice, thresholds and model selection fixed on validation. Scores not probabilities. Cold readers use fallback and cold books cannot be ranked. Recall@10 is low; don't claim production suitability.
- Future research could test current permissioned interaction/exposure data, multiple genuine time windows, richer content features, exploration for new products, diversity constraints and randomized A/B testing with user controls. No claims about real conversion or sales.

See README, methodology, data dictionary, license/attribution, original and sample files, saved models, reports and automated tests.""")
    ]
    return nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','file_extension':'.py','mimetype':'text/x-python'}})
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--execute",action="store_true");ap.add_argument("--kernel",default="python3");ap.add_argument("--in-process",action="store_true")
    args=ap.parse_args();n=create_notebook()
    if args.execute:
        if args.in_process:
            shell=InteractiveShell.instance();cwd=Path.cwd();os.chdir(ROOT)
            try:
                index=0
                for c in n.cells:
                    if c.cell_type!="code":continue
                    index+=1;print(f"Executing cell {index}",flush=True)
                    with capture_output(stdout=True,stderr=True,display=True) as captured:
                        r=shell.run_cell(c.source,store_history=True)
                    if not r.success:raise RuntimeError(f"Cell {index} failed: {captured.stdout} {captured.stderr}") from (r.error_before_exec or r.error_in_exec)
                    c.execution_count=index;c.outputs=[]
                    if captured.stdout:c.outputs.append(nbf.v4.new_output("stream",name="stdout",text=captured.stdout))
                    if captured.stderr:c.outputs.append(nbf.v4.new_output("stream",name="stderr",text=captured.stderr))
                    for rich in captured.outputs:c.outputs.append(nbf.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
            finally:os.chdir(cwd)
            n.metadata["execution_method"]="In-process IPython shell; genuine saved cell outputs; external kernel sockets unavailable in builder."
        else:
            n=NotebookClient(n,timeout=600,kernel_name=args.kernel,resources={"metadata":{"path":str(ROOT)}}).execute()
            n.metadata["execution_method"]="External Jupyter kernel via nbclient"
        n.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
        assert all(o.get("output_type")!="error" for c in n.cells if c.cell_type=="code" for o in c.outputs)
    target=ROOT/"notebooks/Product_Recommendation_System.ipynb";target.parent.mkdir(exist_ok=True)
    nbf.validate(n);nbf.write(n,target)
    if args.execute:
        html,_=HTMLExporter(template_name="lab").from_notebook_node(n,resources={"metadata":{"name":"Product_Recommendation_System"}})
        (ROOT/"reports/Product_Recommendation_System.html").write_text(html,encoding="utf-8")
    print(f"Saved {len(n.cells)} cells, executed {sum(bool(c.get('execution_count')) for c in n.cells if c.cell_type=='code')} code cells.")
if __name__=="__main__":main()
