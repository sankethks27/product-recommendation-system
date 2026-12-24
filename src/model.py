"""Collaborative filtering, ranked evaluation with complete training-known catalog, and explicit rating prediction."""
import json
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib,sklearn
from sklearn.decomposition import TruncatedSVD
from .prepare import ROOT,DATA,REPORTS,MODELS,USER,ITEM,RATING,ROW,SEED,LIKE,prepare,sha
KS=[5,10,20]
RANK_CONFIGS=[('Popularity (positive count)','pop',0),('User cosine KNN (30)','user',30),('User cosine KNN (60)','user',60),('Item cosine KNN (40)','item',40),('Item cosine KNN (80)','item',80),('TruncatedSVD (32 factors)','svd',32),('TruncatedSVD (64 factors)','svd',64)]
RATING_CONFIGS=[('Regularized bias baseline',0),('Biased ALS (12 factors)',12),('Biased ALS (24 factors)',24)]
class History:
    def __init__(self,h):
        self.users=np.sort(h[USER].unique());self.items=np.sort(h[ITEM].unique())
        self.us={int(v):i for i,v in enumerate(self.users)};self.it={int(v):i for i,v in enumerate(self.items)}
        u=np.array([self.us[int(v)] for v in h[USER]],dtype=np.int32);i=np.array([self.it[int(v)] for v in h[ITEM]],dtype=np.int32)
        self.ui=sp.csr_matrix((h[RATING].to_numpy(dtype=np.float32),(u,i)),shape=(len(self.users),len(self.items)))
        self.positive=self.ui.copy();self.positive.data=(self.positive.data>=LIKE).astype(np.float32);self.positive.eliminate_zeros()
        self.pop=np.asarray(self.positive.sum(axis=0)).ravel();self.total=np.asarray(self.ui.getnnz(axis=0)).ravel()
        self.likes=np.asarray(self.positive.getnnz(axis=1)).ravel()
    def profile(self,uid):
        j=self.us.get(int(uid));return j,0 if j is None else int(self.likes[j])
    def seen(self,uid):
        j=self.us.get(int(uid));return np.array([],dtype=np.int32) if j is None else self.ui.getrow(j).indices
def cosine_topk(p,k):
    """p rows are entities, columns liked items/users; shrink overlap, keep top k neighbors."""
    n=p.shape[0];counts=np.asarray(p.sum(axis=1)).ravel();co=(p@p.T).tocsr()
    ind=[];dat=[];ptr=[0]
    for j in range(n):
        a,b=co.indptr[j:j+2];ids=co.indices[a:b];cnt=co.data[a:b];keep=(ids!=j)&(cnt>0)&(counts[ids]>0)&(counts[j]>0)
        ids=ids[keep];cnt=cnt[keep]
        if len(ids):
            val=(cnt/np.sqrt(counts[j]*counts[ids]))*(cnt/(cnt+10.))
            order=np.lexsort((ids,-val))[:k];ind.extend(ids[order]);dat.extend(val[order])
        ptr.append(len(ind))
    out=sp.csr_matrix((np.array(dat,dtype=np.float32),np.array(ind,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=(n,n))
    out.sort_indices();return out
class Ranker:
    def __init__(self,history,name,kind,param):
        self.h=history;self.name=name;self.kind=kind;self.param=param;self.neighbors=None;self.emb=None;self.components=None
        p=history.positive
        if kind=='user':self.neighbors=cosine_topk(p,param)
        elif kind=='item':self.neighbors=cosine_topk(p.T.tocsr(),param)
        elif kind=='svd':
            svd=TruncatedSVD(n_components=param,n_iter=6,random_state=SEED)
            self.emb=np.ascontiguousarray(svd.fit_transform(p),dtype=np.float64);self.components=np.ascontiguousarray(svd.components_,dtype=np.float64)
        elif kind!='pop':raise ValueError(kind)
    def scores(self,uid):
        j,n=self.h.profile(uid)
        if j is None or n==0 or self.kind=='pop':return self.h.pop.astype(float).copy(),'popularity_fallback' if self.kind!='pop' else 'popularity'
        p=self.h.positive
        if self.kind=='user':
            w=self.neighbors.getrow(j);s=(w@p).toarray().ravel();den=float(w.sum())
            if den>0:s=s/den
            else:return self.h.pop.astype(float).copy(),'popularity_fallback'
        elif self.kind=='item':
            s=(p.getrow(j)@self.neighbors).toarray().ravel()/n
            if not np.any(s):return self.h.pop.astype(float).copy(),'popularity_fallback'
        else:s=self.emb[j]@self.components
        return np.asarray(s,dtype=float),self.kind
    def recommend(self,uid,k=20):
        if not 1<=k<=100:raise ValueError('k must be between 1 and 100')
        s,method=self.scores(uid);seen=self.h.seen(uid);s[seen]=-np.inf
        # Primary score; ties broken by observed positive count then numeric book ID.
        ix=np.lexsort((self.h.items,-self.h.pop,-s));ix=ix[np.isfinite(s[ix])][:k]
        return [(int(self.h.items[j]),float(s[j]),method) for j in ix]
def dcg(hits):
    return float(np.sum(np.asarray(hits,dtype=float)/np.log2(np.arange(len(hits))+2)))
def evaluate_ranker(model,target,stage,save_lists=False):
    h=model.h;rows=[];lists=[];all_pos=target[target[RATING].ge(LIKE)]
    for uid,g in all_pos.groupby(USER,sort=True):
        all_rel=set(map(int,g[ITEM]));reachable=all_rel.intersection(h.it);j,n=h.profile(uid)
        r=model.recommend(uid,max(KS));ids=[v[0] for v in r];method=r[0][2] if r else 'none';hits=np.array([int(i in reachable) for i in ids])
        cohort='warm' if j is not None and n>0 else 'known_no_likes' if j is not None else 'cold_reader'
        row={'stage':stage,'model':model.name,USER:int(uid),'cohort':cohort,'method':method,'prior_likes':n,'prior_rated':len(h.seen(uid)),
          'all_relevant':len(all_rel),'reachable_relevant':len(reachable),'unreachable_relevant':len(all_rel)-len(reachable),'candidate_count':len(h.items)-len(h.seen(uid))}
        for k in KS:
            v=hits[:k];hit=int(v.sum());ideal=dcg(np.ones(min(k,len(reachable))))
            row.update({f'hits@{k}':hit,f'precision@{k}':hit/k,f'recall@{k}':hit/len(reachable) if reachable else np.nan,
             f'recall_all@{k}':hit/len(all_rel),f'ndcg@{k}':dcg(v)/ideal if ideal else np.nan,f'hit_rate@{k}':int(hit>0),f'mrr@{k}':1/(int(np.argmax(v))+1) if v.any() else 0.})
        rows.append(row)
        if save_lists:
            for rank,(book,s,m) in enumerate(r,1):lists.append({'stage':stage,'model':model.name,USER:int(uid),'rank':rank,ITEM:book,'score':s,'method':m,'hit_relevant':int(book in reachable)})
    # Catalog coverage across all eval readers with reachable relevant products is based on actual recommendation lists.
    result=pd.DataFrame(rows)
    # list saved for every validation/test model, useful to calculate coverage precisely.
    return result,pd.DataFrame(lists)
def summarize_rank(rows,lists,history):
    summaries=[]
    for stage,model in rows[['stage','model']].drop_duplicates().itertuples(index=False):
        a=rows[(rows.stage==stage)&(rows.model==model)]
        for cohort in ['warm_reachable','all_reachable','all_positive','cold_reader_reachable']:
            if cohort=='warm_reachable':b=a[(a.cohort=='warm')&a.reachable_relevant.gt(0)]
            elif cohort=='all_reachable':b=a[a.reachable_relevant.gt(0)]
            elif cohort=='cold_reader_reachable':b=a[(a.cohort=='cold_reader')&a.reachable_relevant.gt(0)]
            else:b=a
            l=lists[(lists.stage==stage)&(lists.model==model)&lists[USER].isin(b[USER])]
            for k in KS:
                z=l[l['rank'].le(k)];unique=z[ITEM].nunique()
                novelty=float(-np.log2((history.pop[np.array([history.it[int(i)] for i in z[ITEM]],dtype=int)]+1)/(history.pop.sum()+len(history.items))).mean()) if len(z) else np.nan
                rec={'stage':stage,'model':model,'cohort':cohort,'k':k,'readers':len(b),'all_relevant':int(b.all_relevant.sum()),'reachable_relevant':int(b.reachable_relevant.sum()),'mean_candidate_count':b.candidate_count.mean(),
                     'unique_recommended_books':unique,'catalog_coverage':unique/len(history.items),'mean_novelty_bits':novelty}
                for metric in ['precision','recall','recall_all','ndcg','hit_rate','mrr']:rec[metric]=b[f'{metric}@{k}'].mean()
                summaries.append(rec)
    return pd.DataFrame(summaries)
class RatingModel:
    """Observed rating bias baseline + optional regularized residual matrix factorization (ALS)."""
    def __init__(self,h,history,name,k):
        self.h=history;self.name=name;self.k=k;self.mean=float(h[RATING].mean())
        a=np.array([history.us[int(v)] for v in h[USER]],dtype=np.int32);b=np.array([history.it[int(v)] for v in h[ITEM]],dtype=np.int32);y=h[RATING].to_numpy(dtype=float)
        nu,ni=len(history.users),len(history.items);uc=np.bincount(a,minlength=nu);ic=np.bincount(b,minlength=ni)
        self.ub=np.zeros(nu);self.ib=np.zeros(ni)
        for _ in range(8):
            self.ub=np.bincount(a,weights=y-self.mean-self.ib[b],minlength=nu)/(uc+10)
            self.ib=np.bincount(b,weights=y-self.mean-self.ub[a],minlength=ni)/(ic+10)
        self.U=None;self.V=None
        if k:
            residual=y-self.mean-self.ub[a]-self.ib[b]
            r=sp.csr_matrix((residual,(a,b)),shape=(nu,ni));rt=r.T.tocsr()
            rng=np.random.default_rng(SEED);self.U=rng.normal(0,.1,(nu,k));self.V=rng.normal(0,.1,(ni,k));eye=np.eye(k)
            def update(mat,other,out):
                for j in range(mat.shape[0]):
                    lo,hi=mat.indptr[j:j+2];v=other[mat.indices[lo:hi]];z=mat.data[lo:hi]
                    out[j]=np.linalg.solve(v.T@v+(.06*max(1,len(z)))*eye,v.T@z) if len(z) else 0
            for _ in range(6):
                update(r,self.V,self.U);update(rt,self.U,self.V)
    def predict(self,users,items):
        u=np.array([self.h.us.get(int(v),-1) for v in users]);i=np.array([self.h.it.get(int(v),-1) for v in items]);knownu=u>=0;knowni=i>=0
        s=np.full(len(u),self.mean);s[knownu]+=self.ub[u[knownu]];s[knowni]+=self.ib[i[knowni]]
        warm=knownu&knowni
        if self.k:s[warm]+=(self.U[u[warm]]*self.V[i[warm]]).sum(axis=1)
        return np.clip(s,1,5),np.select([warm,knownu,knowni],['warm','cold_book','cold_reader'],default='both_cold')
def evaluate_rating(model,target,stage):
    s,cohort=model.predict(target[USER],target[ITEM]);d=target[[ROW,USER,ITEM,RATING]].copy();d['prediction']=s;d['cohort']=cohort;d['model']=model.name;d['stage']=stage;d['error']=s-d[RATING]
    rows=[]
    for c in ['all','warm','cold_book','cold_reader','both_cold']:
        a=d if c=='all' else d[d.cohort.eq(c)]
        rows.append({'stage':stage,'model':model.name,'cohort':c,'ratings':len(a),'rmse':np.sqrt(np.mean(a.error**2)) if len(a) else np.nan,'mae':np.mean(abs(a.error)) if len(a) else np.nan})
    return pd.DataFrame(rows),d
def fit_and_save(train,val,test,catalog):
    h=History(train);val_rows=[];val_lists=[]
    for name,kind,p in RANK_CONFIGS:
        r=Ranker(h,name,kind,p);a,l=evaluate_ranker(r,val,'validation',True);val_rows.append(a);val_lists.append(l);print('Validation ranking:',name,flush=True)
    vr=pd.concat(val_rows,ignore_index=True);vl=pd.concat(val_lists,ignore_index=True);vs=summarize_rank(vr,vl,h)
    comp=vs[(vs.cohort=='warm_reachable')&(vs.k==10)].sort_values(['ndcg','model'],ascending=[False,True]).copy();selected=str(comp.iloc[0].model);comp['selected']=comp.model.eq(selected)
    comp.to_csv(REPORTS/'ranking_model_comparison.csv',index=False,float_format='%.10f')
    vs.to_csv(REPORTS/'validation_ranking_metrics.csv',index=False,float_format='%.10f');vr.to_csv(REPORTS/'validation_user_metrics.csv',index=False,float_format='%.10f')
    vl.to_csv(REPORTS/'validation_ranked_products.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.10f')
    # Explicit stars use a separate validation criterion, warm RMSE.
    v_rates=[]
    for name,k in RATING_CONFIGS:
        m=RatingModel(train,h,name,k);a,_=evaluate_rating(m,val,'validation');v_rates.append(a);print('Validation stars:',name,flush=True)
    rv=pd.concat(v_rates,ignore_index=True);choice=rv[rv.cohort.eq('warm')].sort_values(['rmse','model']).iloc[0].model;rv['selected']=rv.model.eq(choice)
    rv.to_csv(REPORTS/'validation_rating_metrics.csv',index=False,float_format='%.10f')
    # Frozen algorithm selection; refit on all earlier ratings and use held-out future once.
    earlier=pd.concat([train,val],ignore_index=True);hf=History(earlier);test_rows=[];test_lists=[];selected_model=None
    for name,kind,p in RANK_CONFIGS:
        if name not in [selected,'Popularity (positive count)']:continue
        r=Ranker(hf,name,kind,p);a,l=evaluate_ranker(r,test,'test',True);test_rows.append(a);test_lists.append(l)
        if name==selected:selected_model=r
        print('Final ranking:',name,flush=True)
    tr=pd.concat(test_rows,ignore_index=True);tl=pd.concat(test_lists,ignore_index=True);ts=summarize_rank(tr,tl,hf)
    ts.to_csv(REPORTS/'test_ranking_metrics.csv',index=False,float_format='%.10f');tr.to_csv(REPORTS/'test_user_metrics.csv',index=False,float_format='%.10f')
    tl.merge(catalog[[ITEM,'title','authors']],on=ITEM,how='left').to_csv(REPORTS/'test_ranked_products.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.10f')
    selected_rating=None;rate_rows=[];rating_preds=[]
    for name,k in RATING_CONFIGS:
        if name not in [choice,'Regularized bias baseline']:continue
        m=RatingModel(earlier,hf,name,k);a,p=evaluate_rating(m,test,'test');rate_rows.append(a);rating_preds.append(p)
        if name==choice:selected_rating=m
    rt=pd.concat(rate_rows,ignore_index=True);rp=pd.concat(rating_preds,ignore_index=True)
    rt.to_csv(REPORTS/'test_rating_metrics.csv',index=False,float_format='%.10f');rp.to_csv(REPORTS/'test_rating_predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.10f')
    # Paired warm-user bootstrap difference vs popularity on fixed predictions; not population inference.
    a=tr[(tr.model==selected)&(tr.cohort=='warm')&tr.reachable_relevant.gt(0)].set_index(USER)
    b=tr[(tr.model=='Popularity (positive count)')&(tr.cohort=='warm')&tr.reachable_relevant.gt(0)].set_index(USER).loc[a.index]
    rng=np.random.default_rng(SEED+11);boot=[]
    for metric in ['ndcg@10','recall@10','precision@10']:
        v=(a[metric]-b[metric]).to_numpy();res=np.array([rng.choice(v,len(v),replace=True).mean() for _ in range(1000)])
        boot.append({'metric':metric,'mean_difference':float(v.mean()),'ci_low':float(np.quantile(res,.025)),'ci_high':float(np.quantile(res,.975)),'readers':len(v),'replicates':1000})
    pd.DataFrame(boot).to_csv(REPORTS/'paired_bootstrap_intervals.csv',index=False,float_format='%.10f')
    m={'selected_ranking_model':selected,'rank_selection_rule':'Maximize validation warm_reachable nDCG@10; alphabetical tie break; no test tuning','validation_warm_ndcg_at_10':float(comp.iloc[0].ndcg),'selected_rating_model':choice,'rating_selection_rule':'Minimum validation warm RMSE, alphabetical tie break','relevance':'Observed stars >= 4; unobserved items not confirmed negatives','sample_readers':int(pd.concat([earlier,test])[USER].nunique()),'train_ratings':len(train),'validation_ratings':len(val),'test_ratings':len(test),'final_history_readers':len(hf.users),'final_catalog_books':len(hf.items),
      'test_warm_ranking':ts[(ts.model==selected)&(ts.cohort=='warm_reachable')&(ts.k==10)].iloc[0].to_dict(),'test_warm_popularity':ts[(ts.model=='Popularity (positive count)')&(ts.cohort=='warm_reachable')&(ts.k==10)].iloc[0].to_dict(),
      'test_all_positive':ts[(ts.model==selected)&(ts.cohort=='all_positive')&(ts.k==10)].iloc[0].to_dict(),'test_warm_rating':rt[(rt.model==choice)&(rt.cohort=='warm')].iloc[0].to_dict(),'test_all_rating':rt[(rt.model==choice)&(rt.cohort=='all')].iloc[0].to_dict(),'test_warm_rating_baseline':rt[(rt.model=='Regularized bias baseline')&(rt.cohort=='warm')].iloc[0].to_dict(),
      'limitations':'Historical reader ratings, not purchases, exposures, clicks or revenue; time order proxy only; full training-known catalog but missing feedback not confirmed negative. Cold readers receive popularity; new books excluded from ranked candidates. Conditional warm metrics are not full-population performance. Not live inventory or prices.'}
    (REPORTS/'model_metrics.json').write_text(json.dumps(m,indent=2,default=lambda v:v.item() if hasattr(v,'item') else str(v))+'\n',encoding='utf-8')
    rp_path=MODELS/'product_ranker.joblib';stars_path=MODELS/'rating_predictor.joblib'
    joblib.dump(selected_model,rp_path,compress=3);joblib.dump(selected_rating,stars_path,compress=3)
    meta={'ranker':{'artifact':rp_path.name,'sha256':sha(rp_path),'model':selected},'rating_model':{'artifact':stars_path.name,'sha256':sha(stars_path),'model':choice},'sklearn_version':sklearn.__version__,'numpy_version':np.__version__,'known_catalog':len(hf.items),'history_readers':len(hf.users),'warning':'Trusted joblib only. Historical recommendation score is not probability, rating, price or purchase propensity. Rating predictor is separate.'}
    (MODELS/'model_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(comp[['model','readers','precision','recall','ndcg','hit_rate','catalog_coverage','selected']].to_string(index=False),flush=True);print(json.dumps(m,indent=2,default=lambda x:x.item()),flush=True)
    return comp,vs,ts,rv,rt,m
def main():
    _,train,val,test,catalog,_=prepare();fit_and_save(train,val,test,catalog)
if __name__=='__main__':
    from src.model import main as _main
    _main()
