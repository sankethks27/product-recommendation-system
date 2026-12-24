"""Prepare actual goodbooks-10k ratings: a deterministic reader sample and ordered split."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data/processed';REPORTS=ROOT/'reports';MODELS=ROOT/'models'
ARCHIVE=ROOT/'data/original/ratings.zip';BOOKS=ROOT/'data/original/books.csv';SAMPLE=ROOT/'data/original/sampled_ratings.csv'
SEED=42;N_USERS=2500;LIKE=4
USER='user_id';ITEM='book_id';RATING='rating';ROW='source_row'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    for p in [DATA,REPORTS,MODELS]:p.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(ARCHIVE,dtype={USER:'int32',ITEM:'int32',RATING:'int8'})
    assert list(raw.columns)==[USER,ITEM,RATING] and raw.notna().all().all()
    assert raw[RATING].between(1,5).all()
    books=pd.read_csv(BOOKS);assert books[ITEM].is_unique and books.title.notna().all()
    duplicate_count=int(raw.duplicated([USER,ITEM]).sum());assert duplicate_count==0
    all_users=np.sort(raw[USER].unique());sample_users=np.sort(np.random.default_rng(SEED).choice(all_users,size=N_USERS,replace=False))
    sample=raw[raw[USER].isin(sample_users)].copy();sample.insert(0,ROW,sample.index+1)
    # All actual source rows for sampled readers; row order is the source's time ordering, no exact timestamps.
    sample.to_csv(SAMPLE,index=False)
    cut1=int(.7*len(raw));cut2=int(.85*len(raw))
    sample['split']=np.select([sample[ROW].le(cut1),sample[ROW].le(cut2)],['train','validation'],default='test')
    sample['is_relevant']=sample[RATING].ge(LIKE).astype('int8')
    train=sample[sample.split.eq('train')].copy();val=sample[sample.split.eq('validation')].copy();test=sample[sample.split.eq('test')].copy()
    assert train[ROW].max()<val[ROW].min()<test[ROW].min()
    assert len(sample)==len(train)+len(val)+len(test) and not sample.duplicated([USER,ITEM]).any()
    catalog=books[[ITEM,'title','authors','original_publication_year','language_code']].copy()
    catalog.to_csv(DATA/'product_catalog.csv',index=False)
    sample.to_csv(DATA/'sampled_ratings_with_splits.csv',index=False)
    for name,d in [('train',train),('validation',val),('test',test)]:d.to_csv(DATA/f'{name}_ratings.csv',index=False)
    pd.DataFrame({USER:sample_users}).to_csv(DATA/'sampled_reader_ids.csv',index=False)
    split=[]
    for name,d,h in [('train',train,None),('validation',val,train),('test',test,pd.concat([train,val]))]:
        rec={'split':name,'ratings':len(d),'readers':d[USER].nunique(),'books':d[ITEM].nunique(),'relevant_ratings':int(d.is_relevant.sum()),'mean_rating':d[RATING].mean(),'source_row_min':d[ROW].min(),'source_row_max':d[ROW].max()}
        if h is not None:
            known_u=d[USER].isin(h[USER]);known_i=d[ITEM].isin(h[ITEM]);prior_likes=d[USER].isin(h.loc[h.is_relevant.eq(1),USER])
            rec.update({'cold_reader_ratings':int((~known_u).sum()),'cold_book_ratings':int((~known_i).sum()),'known_reader_book_ratings':int((known_u&known_i).sum()),'warm_like_ratings':int((prior_likes&known_i&d.is_relevant.eq(1)).sum()),'unreachable_likes':int((~known_i&d.is_relevant.eq(1)).sum())})
        split.append(rec)
    pd.DataFrame(split).to_csv(REPORTS/'split_summary.csv',index=False)
    dist=pd.concat([raw[RATING].value_counts().rename('full_source'),sample[RATING].value_counts().rename('sample'),train[RATING].value_counts().rename('train')],axis=1).sort_index().rename_axis('rating').reset_index()
    dist.to_csv(REPORTS/'rating_distribution.csv',index=False)
    users=train.groupby(USER)[RATING].agg(ratings='size',mean_rating='mean',likes=lambda r:r.ge(LIKE).sum()).reset_index()
    items=train.groupby(ITEM)[RATING].agg(ratings='size',mean_rating='mean',likes=lambda r:r.ge(LIKE).sum()).reset_index().merge(catalog[[ITEM,'title','authors']],on=ITEM,how='left')
    users.to_csv(REPORTS/'training_reader_activity.csv',index=False);items.to_csv(REPORTS/'training_book_popularity.csv',index=False)
    q={'source_ratings':len(raw),'source_readers':int(raw[USER].nunique()),'source_books':int(raw[ITEM].nunique()),'source_rating_columns':len(raw.columns),'source_missing_cells':int(raw.isna().sum().sum()),'source_duplicate_reader_book_pairs':duplicate_count,'catalog_rows':len(books),'sample_seed':SEED,'sample_readers':len(sample_users),'sample_ratings':len(sample),'sample_books':int(sample[ITEM].nunique()),'sample_sparsity':float(1-len(sample)/(len(sample_users)*sample[ITEM].nunique())),'training_ratings':len(train),'validation_ratings':len(val),'test_ratings':len(test),'train_book_count':int(train[ITEM].nunique()),'train_reader_count':int(train[USER].nunique()),'global_train_row_cut':cut1,'global_validation_row_cut':cut2,'relevance_rating_at_least':LIKE,'source_archive_sha256':sha(ARCHIVE),'source_books_sha256':sha(BOOKS),'sample_csv_sha256':sha(SAMPLE),'notes':'Book products; explicit historical reader ratings, not confirmed customer purchases. Publisher reports time-sorted rows but no timestamps; global row-order holdout only. Sample is 2,500 reader IDs selected independently of rating values; all their actual ratings included. No metadata aggregate ratings used as predictive features.'}
    (REPORTS/'data_quality.json').write_text(json.dumps(q,indent=2)+'\n')
    manifest={'dataset':'goodbooks-10k','author':'Zygmunt Zając','year':2017,'dataset_url':'https://github.com/zygmuntz/goodbooks-10k','citation_url':'https://fastml.com/goodbooks-10k-a-new-dataset-for-book-recommendations/','source_ratings_url':'https://github.com/zygmuntz/goodbooks-10k/releases/download/v1.0/ratings.zip','source_books_url':'https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv','license':'CC BY-SA 4.0','license_url':'https://creativecommons.org/licenses/by-sa/4.0/','source_zip_sha256':q['source_archive_sha256'],'source_books_sha256':q['source_books_sha256'],'sample_csv_sha256':q['sample_csv_sha256'],'changes':'Original full ratings.zip and books.csv unchanged. Sample all ratings of 2500 deterministic reader IDs, augment with one-based source row, split and relevance indicator; derived ratings, catalog, report data and adapted source data shared under CC BY-SA 4.0. No fabricated data.'}
    (ROOT/'data/source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(q,indent=2),flush=True)
    return sample,train,val,test,catalog,q
if __name__=='__main__':prepare()
