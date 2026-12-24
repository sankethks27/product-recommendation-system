"""Generate offline product recommendations and optional star predictions."""
import argparse,json
import numpy as np
import pandas as pd
import joblib,sklearn
from .prepare import DATA,REPORTS,MODELS,USER,ITEM,RATING,ROW,sha
def load_models():
    meta=json.loads((MODELS/'model_metadata.json').read_text());models=[]
    if sklearn.__version__!=meta['sklearn_version']:raise ValueError(f"Install scikit-learn {meta['sklearn_version']}")
    for key in ['ranker','rating_model']:
        p=MODELS/meta[key]['artifact']
        if sha(p)!=meta[key]['sha256']:raise ValueError('Model digest mismatch; do not load untrusted joblib.')
        models.append(joblib.load(p))
    return models[0],models[1],meta
def recommend_products(model,catalog,reader,k=10):
    if not isinstance(reader,(int,np.integer)) or reader<0:raise ValueError('Reader ID must be a nonnegative whole number')
    rec=model.recommend(reader,k)
    result=pd.DataFrame(rec,columns=[ITEM,'recommendation_score','method'])
    result.insert(0,'rank',np.arange(1,len(result)+1));result.insert(0,USER,reader)
    return result.merge(catalog[[ITEM,'title','authors']],on=ITEM,how='left')
def similar_books(model,catalog,book,k=10):
    if not 1<=k<=100:raise ValueError('k must be 1..100')
    h=model.h;j=h.it.get(int(book))
    if j is None:raise ValueError('Book has no earlier ratings; item similarity is unavailable.')
    p=h.positive;x=p.getcol(j)
    cnt=(p.T@x).toarray().ravel();sizes=np.asarray(p.sum(axis=0)).ravel();den=np.sqrt(sizes[j]*sizes)
    sim=np.divide(cnt,den,out=np.zeros_like(cnt),where=den>0)*(cnt/(cnt+10))
    sim[j]=0
    order=np.lexsort((h.items,-h.pop,-sim));order=order[sim[order]>0][:k]
    result=pd.DataFrame({'source_book_id':book,'rank':np.arange(1,len(order)+1),ITEM:h.items[order],'shrunk_cosine':sim[order],'shared_likers':cnt[order].astype(int)})
    return result.merge(catalog[[ITEM,'title','authors']],on=ITEM,how='left')
def make_examples(ranker,rating,catalog):
    t=pd.read_csv(DATA/'test_ratings.csv');h=pd.concat([pd.read_csv(DATA/'train_ratings.csv'),pd.read_csv(DATA/'validation_ratings.csv')])
    actual=sorted(t[USER].unique());warm=next(int(u) for u in actual if ranker.h.profile(u)[1]>=10)
    cold=next(int(u) for u in actual if ranker.h.profile(u)[0] is None)
    examples=pd.concat([recommend_products(ranker,catalog,warm,10).assign(example='warm_reader'),recommend_products(ranker,catalog,cold,10).assign(example='cold_reader')],ignore_index=True)
    examples.to_csv(REPORTS/'recommendation_examples.csv',index=False,float_format='%.12g')
    hist=h[h[USER].eq(warm)].sort_values(ROW,ascending=False).head(10).merge(catalog[[ITEM,'title','authors']],on=ITEM)
    hist.to_csv(REPORTS/'example_reader_history.csv',index=False)
    popular=int(ranker.h.items[np.argmax(ranker.h.pop)])
    similar=similar_books(ranker,catalog,popular,10);similar.to_csv(REPORTS/'similar_books_example.csv',index=False,float_format='%.12g')
    stars=t.sort_values(ROW).head(10)[[ROW,USER,ITEM,RATING]].copy();stars['predicted_rating'],stars['cohort']=rating.predict(stars[USER],stars[ITEM])
    stars.merge(catalog[[ITEM,'title','authors']],on=ITEM).to_csv(REPORTS/'rating_example_predictions.csv',index=False,float_format='%.12g')
    return examples,hist,similar,stars
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--user-id',type=int);p.add_argument('--similar-book-id',type=int);p.add_argument('--rating-user',type=int);p.add_argument('--rating-book',type=int);p.add_argument('--k',type=int,default=10);p.add_argument('--output')
    a=p.parse_args();r,m,meta=load_models();catalog=pd.read_csv(DATA/'product_catalog.csv')
    if (a.rating_user is None)!=(a.rating_book is None):p.error('Specify both --rating-user and --rating-book')
    if sum([a.user_id is not None,a.similar_book_id is not None,a.rating_user is not None])>1:p.error('Choose one prediction mode')
    if a.user_id is not None:out=recommend_products(r,catalog,a.user_id,a.k)
    elif a.similar_book_id is not None:out=similar_books(r,catalog,a.similar_book_id,a.k)
    elif a.rating_user is not None:
        s,c=m.predict([a.rating_user],[a.rating_book]);out=pd.DataFrame({USER:[a.rating_user],ITEM:[a.rating_book],'predicted_rating':s,'cohort':c})
    else:out,*_=make_examples(r,m,catalog)
    if a.output:out.to_csv(a.output,index=False)
    print('Historical, offline book suggestions; not purchase probability, price, or current inventory.')
    print(out.to_string(index=False))
if __name__=='__main__':main()
