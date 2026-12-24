"""Verify source integrity, sample, ranked lists, selection rules, cold starts and saved results."""
import json,unittest
from zipfile import ZipFile
import numpy as np
import pandas as pd
from src.prepare import ROOT,DATA,REPORTS,MODELS,ARCHIVE,BOOKS,SAMPLE,USER,ITEM,RATING,ROW,sha
from src.predict import load_models,recommend_products,similar_books
from src.model import dcg
class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample=pd.read_csv(SAMPLE);cls.train=pd.read_csv(DATA/'train_ratings.csv');cls.val=pd.read_csv(DATA/'validation_ratings.csv');cls.test=pd.read_csv(DATA/'test_ratings.csv')
        cls.earlier=pd.concat([cls.train,cls.val],ignore_index=True);cls.catalog=pd.read_csv(DATA/'product_catalog.csv')
        cls.metrics=json.loads((REPORTS/'model_metrics.json').read_text())
        cls.ranker,cls.rating,cls.meta=load_models()
    def report(self,n):return pd.read_csv(REPORTS/n,float_precision='round_trip')
    def test_01_source_integrity_and_sample(self):
        manifest=json.loads((ROOT/'data/source_manifest.json').read_text())
        self.assertEqual(sha(ARCHIVE),'2dd0ea8e800860279d7305e88a481ff12090fe5bb54b1321a3854a3b651ebd2e')
        self.assertEqual(sha(BOOKS),'4d21d0e0433128657c752e3a3d0405ac0ec11675d6c70c64cb0abf4ab1acb76a')
        self.assertEqual(sha(ARCHIVE),manifest['source_zip_sha256'])
        self.assertEqual(sha(SAMPLE),manifest['sample_csv_sha256'])
        with ZipFile(ARCHIVE) as z:self.assertIsNone(z.testzip());self.assertEqual(z.namelist(),['ratings.csv'])
        raw=pd.read_csv(ARCHIVE,dtype={USER:'int32',ITEM:'int32',RATING:'int8'})
        self.assertEqual(raw.shape,(5976479,3));self.assertEqual(raw[USER].nunique(),53424);self.assertEqual(raw[ITEM].nunique(),10000)
        self.assertFalse(raw.isna().any().any());self.assertFalse(raw.duplicated([USER,ITEM]).any())
        ids=np.sort(np.random.default_rng(42).choice(np.sort(raw[USER].unique()),size=2500,replace=False))
        expected=raw[raw[USER].isin(ids)].copy();expected.insert(0,ROW,expected.index+1)
        pd.testing.assert_frame_equal(self.sample,expected.reset_index(drop=True),check_dtype=False)
        self.assertEqual(len(self.sample),280960)
        self.assertEqual(self.catalog[ITEM].nunique(),10000)
        self.assertIn('ShareAlike', (ROOT/'data/original/LICENSE').read_text())
    def test_02_ordered_splits_and_labels(self):
        self.assertEqual((len(self.train),len(self.val),len(self.test)),(197436,40912,42612))
        self.assertTrue(self.train[ROW].le(4183535).all());self.assertTrue(self.val[ROW].between(4183536,5080007).all());self.assertTrue(self.test[ROW].gt(5080007).all())
        d=pd.concat([self.train,self.val,self.test]).sort_values(ROW)
        pd.testing.assert_frame_equal(d[self.sample.columns].reset_index(drop=True),self.sample)
        self.assertFalse(d.duplicated([USER,ITEM]).any())
        np.testing.assert_array_equal(d.is_relevant,d[RATING].ge(4).astype(int))
    def test_03_validation_selection(self):
        a=self.report('ranking_model_comparison.csv');self.assertEqual(len(a),7);self.assertEqual(a.selected.sum(),1)
        w=a[a.selected].iloc[0];self.assertEqual(w.model,self.metrics['selected_ranking_model']);self.assertAlmostEqual(w.ndcg,a.ndcg.max())
        r=self.report('validation_rating_metrics.csv');b=r[r.cohort.eq('warm')]
        self.assertEqual(len(b),3);self.assertEqual(b[b.selected].iloc[0].model,self.metrics['selected_rating_model']);self.assertAlmostEqual(b[b.selected].rmse.iloc[0],b.rmse.min())
    def test_04_history_and_no_future_items(self):
        h=self.ranker.h
        self.assertEqual(set(h.users),set(self.earlier[USER]));self.assertEqual(set(h.items),set(self.earlier[ITEM]))
        self.assertEqual((len(h.users),len(h.items)),(2373,9616))
        self.assertEqual(h.ui.nnz,len(self.earlier));self.assertEqual(h.positive.nnz,int(self.earlier.is_relevant.sum()))
        self.assertEqual(self.meta['ranker']['sha256'],sha(MODELS/self.meta['ranker']['artifact']))
        self.assertEqual(self.meta['rating_model']['sha256'],sha(MODELS/self.meta['rating_model']['artifact']))
        # Every validation/test recommendation is earlier-known and unseen, including cold readers.
        for name,hist in [('validation',self.train),('test',self.earlier)]:
            lists=self.report(f'{name}_ranked_products.csv.gz')
            self.assertTrue(lists[ITEM].isin(hist[ITEM]).all())
            self.assertFalse(lists.duplicated(['model',USER,ITEM]).any())
            self.assertTrue(lists.groupby(['model',USER])['rank'].nunique().eq(20).all())
            self.assertTrue(lists.merge(hist[[USER,ITEM]],on=[USER,ITEM],how='inner').empty)
            target=self.val if name=='validation' else self.test
            joined=lists.merge(target[target[RATING].ge(4)][[USER,ITEM]].assign(actual=1),on=[USER,ITEM],how='left')
            np.testing.assert_array_equal(joined.hit_relevant,joined.actual.fillna(0).astype(int))
    def test_05_ranking_metric_reconciliation(self):
        m=self.metrics;d=self.report('test_user_metrics.csv');lists=self.report('test_ranked_products.csv.gz')
        for name,summary in [(m['selected_ranking_model'],m['test_warm_ranking']),('Popularity (positive count)',m['test_warm_popularity'])]:
            a=d[(d.model==name)&d.cohort.eq('warm')&d.reachable_relevant.gt(0)]
            self.assertEqual(len(a),1220)
            b=lists[(lists.model==name)&lists[USER].isin(a[USER])&lists['rank'].le(10)]
            self.assertEqual(b[ITEM].nunique(),summary['unique_recommended_books'])
            for u,g in b.groupby(USER):
                v=g.sort_values('rank').hit_relevant.to_numpy();row=a[a[USER]==u].iloc[0]
                self.assertEqual(int(v.sum()),row['hits@10'])
                self.assertAlmostEqual(dcg(v)/dcg(np.ones(min(10,row.reachable_relevant))),row['ndcg@10'],places=9)
            for metric in ['precision','recall','ndcg','hit_rate','mrr','recall_all']:
                self.assertAlmostEqual(a[f'{metric}@10'].mean(),summary[metric],places=9)
            self.assertAlmostEqual(b[ITEM].nunique()/len(self.ranker.h.items),summary['catalog_coverage'])
        self.assertEqual(m['test_all_positive']['all_relevant'],int(self.test.is_relevant.sum()))
        self.assertEqual(m['test_all_positive']['reachable_relevant'],int((self.test.is_relevant.eq(1)&self.test[ITEM].isin(self.earlier[ITEM])).sum()))
    def test_06_saved_ranker_and_cold_start(self):
        lists=self.report('test_ranked_products.csv.gz');lists=lists[lists.model.eq(self.metrics['selected_ranking_model'])]
        # Re-score every later-positive reader using saved model; reproduce top 20, scores and tie ordering.
        for uid,g in lists.groupby(USER):
            actual=self.ranker.recommend(int(uid),20);stored=g.sort_values('rank')
            np.testing.assert_array_equal([a[0] for a in actual],stored[ITEM])
            np.testing.assert_allclose([a[1] for a in actual],stored.score,atol=1e-8,rtol=1e-8)
            self.assertEqual([a[2] for a in actual],stored.method.tolist())
        cold=next(int(u) for u in sorted(self.test[USER].unique()) if u not in self.ranker.h.us)
        rec=recommend_products(self.ranker,self.catalog,cold,10)
        self.assertTrue(rec.method.eq('popularity_fallback').all())
        self.assertTrue(rec.title.notna().all());self.assertTrue(rec[ITEM].is_unique)
        with self.assertRaises(ValueError):recommend_products(self.ranker,self.catalog,27,0)
        with self.assertRaises(ValueError):similar_books(self.ranker,self.catalog,-1,10)
    def test_07_rating_predictions(self):
        a=self.report('test_rating_predictions.csv.gz');a=a[a.model.eq(self.metrics['selected_rating_model'])]
        self.assertEqual(len(a),len(self.test))
        s,c=self.rating.predict(a[USER],a[ITEM]);np.testing.assert_allclose(s,a.prediction,atol=1e-9)
        np.testing.assert_array_equal(c,a.cohort)
        self.assertTrue(a.prediction.between(1,5).all())
        for stage,summary in [('warm',self.metrics['test_warm_rating']),('all',self.metrics['test_all_rating'])]:
            b=a if stage=='all' else a[a.cohort.eq(stage)]
            self.assertAlmostEqual(np.sqrt(np.mean((b.prediction-b[RATING])**2)),summary['rmse'],places=9)
            self.assertAlmostEqual(np.mean(abs(b.prediction-b[RATING])),summary['mae'],places=9)
        self.assertEqual(self.rating.predict([9999999],[9999999])[1][0],'both_cold')
    def test_08_examples_and_uncertainty(self):
        e=self.report('recommendation_examples.csv');self.assertEqual(len(e),20)
        for uid,g in e.groupby(USER):
            actual=recommend_products(self.ranker,self.catalog,int(uid),10)
            np.testing.assert_array_equal(g[ITEM],actual[ITEM]);np.testing.assert_allclose(g.recommendation_score,actual.recommendation_score,rtol=1e-9)
            self.assertTrue(g.title.notna().all());self.assertTrue(g.merge(self.earlier[[USER,ITEM]],on=[USER,ITEM]).empty)
        similar=self.report('similar_books_example.csv');self.assertEqual(len(similar),10);self.assertTrue(similar.shrunk_cosine.gt(0).all());self.assertFalse(similar[ITEM].eq(similar.source_book_id).any())
        bs=self.report('paired_bootstrap_intervals.csv');self.assertEqual(len(bs),3);self.assertTrue(bs.replicates.eq(1000).all());self.assertTrue(bs.ci_low.le(bs.mean_difference).all() and bs.ci_high.ge(bs.mean_difference).all())
    def test_09_notebook_and_figures(self):
        n=json.loads((ROOT/'notebooks/Product_Recommendation_System.ipynb').read_text());code=[x for x in n['cells'] if x['cell_type']=='code']
        self.assertEqual(len(code),12);self.assertEqual([x['execution_count'] for x in code],list(range(1,13)))
        outs=[o for c in code for o in c['outputs']]
        self.assertFalse(any(o['output_type']=='error' for o in outs))
        self.assertEqual(sum('image/png' in o.get('data',{}) for o in outs),14)
        self.assertIn('Notebook reconciliation checks: PASS',json.dumps(outs))
        self.assertEqual(len(list((REPORTS/'figures').glob('*.png'))),13)
        self.assertGreater((REPORTS/'Product_Recommendation_System.html').stat().st_size,100000)
        self.assertGreater((REPORTS/'product_recommendation_overview.png').stat().st_size,10000)
if __name__=='__main__':unittest.main()
