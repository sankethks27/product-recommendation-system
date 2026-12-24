"""Aggregate EDA, ranking and rating evaluation figures and dashboard."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.patches import FancyBboxPatch
from .prepare import DATA,REPORTS,USER,ITEM,RATING
FIG=REPORTS/'figures';INK='#193747';TEAL='#087f86';BLUE='#5279a3';GOLD='#be8847';MUTED='#58717e';GRID='#dce7ea';BG='#eff5f6'
def init():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,'axes.titleweight':'bold','axes.titlecolor':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.grid':True,'grid.color':GRID,'axes.axisbelow':True,'legend.frameon':False,'figure.facecolor':'white'})
def csv(n):return pd.read_csv(REPORTS/n)
def header(f,t,s):f.text(.045,.965,t,fontsize=19,fontweight='bold',va='top');f.text(.045,.91,s,fontsize=10,color=MUTED,va='top')
def save(f,n):
    FIG.mkdir(exist_ok=True);f.savefig(FIG/n,dpi=165,bbox_inches='tight',pad_inches=.24,facecolor=f.get_facecolor());plt.close(f)
def split(q,s):
    f,a=plt.subplots(figsize=(11,4.8));f.subplots_adjust(top=.7,bottom=.19,left=.13,right=.95)
    header(f,'Real ratings, reproducible sample, ordered holdout','5,976,479 source ratings • 2,500 randomly selected reader IDs • no fabricated ratings')
    x=0
    for i,(r,col) in enumerate(zip(s.itertuples(),[BLUE,GOLD,TEAL])):
        a.barh([0],[r.ratings],left=x,color=col,height=.48)
        a.text(x+r.ratings/2,0,f'{r.split.title()}\n{r.ratings:,}',ha='center',va='center',color='white',fontweight='bold',fontsize=12);x+=r.ratings
    a.set_xlim(0,x);a.set_yticks([]);a.set_xlabel('Sampled reader–book ratings in source row order');a.set_title(f'{q["sample_ratings"]:,} ratings • {q["sample_readers"]:,} readers • {q["sample_books"]:,} book products')
    save(f,'01_source_sample_ordered_split.png')
def distributions():
    d=csv('rating_distribution.csv');f,a=plt.subplots(figsize=(10.5,5.1));f.subplots_adjust(top=.74,bottom=.15,left=.10,right=.95)
    header(f,'Most observed ratings are four or five stars','Source and sampled training rating mix • relevance defined as observed rating ≥ 4')
    x=d.rating.to_numpy();w=.33
    for j,(c,col,label) in enumerate([('full_source',BLUE,'Full source'),('train',TEAL,'Sampled training')]):
        v=d[c]/d[c].sum();a.bar(x+(j-.5)*w,v,width=w,color=col,label=label)
    a.set_xticks(x);a.set_xlabel('Explicit reader rating (stars)');a.set_ylabel('Share of ratings');a.yaxis.set_major_formatter(PercentFormatter(1));a.legend(loc='upper left')
    save(f,'02_rating_distribution.png')
def activity():
    u=csv('training_reader_activity.csv');i=csv('training_book_popularity.csv')
    f,axs=plt.subplots(1,2,figsize=(11.3,5.0));f.subplots_adjust(top=.74,bottom=.16,left=.1,right=.96,wspace=.33)
    header(f,'Activity is sparse and uneven across readers and books','Training only • log-scaled counts • long-tail items have fewer co-rating signals')
    for a,d,lab,c in [(axs[0],u,'Ratings per reader',BLUE),(axs[1],i,'Ratings per book',TEAL)]:
        z=np.log10(d.ratings);a.hist(z,bins=27,color=c,alpha=.9);a.axvline(np.median(z),color=GOLD,ls='--',label=f'Median {int(d.ratings.median())}');a.set_xlabel('log10('+lab.lower()+')');a.set_ylabel('Entities');a.set_title(lab);a.legend()
    save(f,'03_training_activity_distributions.png')
def matrix():
    t=pd.read_csv(DATA/'train_ratings.csv');us=t[USER].drop_duplicates().sort_values().head(80);it=t[ITEM].drop_duplicates().sort_values().head(100)
    p=t[t[USER].isin(us)&t[ITEM].isin(it)].pivot(index=USER,columns=ITEM,values=RATING).reindex(index=us,columns=it)
    f,a=plt.subplots(figsize=(10.4,5.7));f.subplots_adjust(top=.76,bottom=.13,left=.11,right=.92)
    header(f,'A user–item matrix contains mostly unobserved cells','80 lowest-ID training readers × 100 lowest-ID training books; white = no observed rating, not dislike')
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('white')
    im=a.imshow(np.ma.masked_invalid(p.to_numpy()),cmap=cmap,vmin=1,vmax=5,aspect='auto');a.grid(False);a.set_xlabel('Training book columns (ordered IDs)');a.set_ylabel('Training reader rows (ordered IDs)');a.set_xticks([]);a.set_yticks([])
    cb=f.colorbar(im,ax=a,shrink=.85,ticks=[1,2,3,4,5]);cb.set_label('Observed stars')
    save(f,'04_sparse_rating_matrix.png')
def popularity():
    i=csv('training_book_popularity.csv').sort_values('likes',ascending=False).head(12).sort_values('likes')
    labels=[str(v)[:42]+'…' if len(str(v))>42 else str(v) for v in i.title]
    f,a=plt.subplots(figsize=(11.2,6));f.subplots_adjust(top=.8,bottom=.13,left=.34,right=.94)
    header(f,'Popularity provides a strong nonpersonalized baseline','Training-only counts of actual 4–5 star ratings; titles from the source catalog')
    a.barh(np.arange(len(i)),i.likes,color=BLUE);a.set_yticks(np.arange(len(i)),labels);a.set_xlabel('Training positive ratings')
    for y,v in enumerate(i.likes):a.text(v+3,y,f'{v}',va='center',fontsize=9)
    a.set_xlim(0,i.likes.max()*1.17)
    save(f,'05_training_popular_books.png')
def compare(m):
    d=csv('ranking_model_comparison.csv');f,a=plt.subplots(figsize=(11.2,5.6));f.subplots_adjust(top=.78,bottom=.14,left=.32,right=.94)
    header(f,'64-factor SVD wins the validation ranking comparison','Warm readers with ≥1 reachable later positive • complete training-known catalog • nDCG@10')
    y=np.arange(len(d));a.barh(y,d.ndcg,color=[TEAL if s else BLUE for s in d.selected],height=.6)
    for j,v in enumerate(d.ndcg):a.text(v+.0009,j,f'{v:.4f}',va='center')
    a.set_yticks(y,d.model);a.invert_yaxis();a.set_xlim(0,d.ndcg.max()*1.24);a.set_xlabel('Validation nDCG@10 (higher is better)')
    save(f,'06_validation_ranking_models.png')
def test_metrics(m):
    d=csv('test_ranking_metrics.csv');d=d[(d.cohort=='warm_reachable')&(d.k==10)];p=d.set_index('model')
    f,a=plt.subplots(figsize=(11.2,5.3));f.subplots_adjust(top=.73,bottom=.15,left=.13,right=.95)
    header(f,'Personalization improves top-10 retrieval on warm readers','1,220 eligible readers • average ~9,530 candidate books per reader • positive = later 4–5 star rating')
    fields=['precision','recall','ndcg','hit_rate'];labs=['Precision@10','Recall@10','nDCG@10','Hit rate@10'];x=np.arange(len(fields));w=.30
    for off,name,col,l in [(-w/2,'Popularity (positive count)',BLUE,'Popularity'),(w/2,m['selected_ranking_model'],TEAL,'64-factor SVD')]:
        v=p.loc[name,fields].to_numpy(dtype=float);a.bar(x+off,v,width=w,color=col,label=l)
        for xx,vv in zip(x+off,v):a.text(xx,vv+.009,f'{vv:.3f}',ha='center',fontsize=9)
    a.set_xticks(x,labs);a.set_ylim(0,.33);a.set_ylabel('Metric (0–1)');a.legend(loc='upper left');save(f,'07_holdout_top10_metrics.png')
def k_curve(m):
    d=csv('test_ranking_metrics.csv');d=d[d.cohort.eq('warm_reachable')]
    f,axs=plt.subplots(1,2,figsize=(11.5,5.3));f.subplots_adjust(top=.74,bottom=.15,left=.1,right=.95,wspace=.32)
    header(f,'More recommendation slots retrieve more liked books','Full-catalog evaluation at K=5, 10 and 20; larger lists trade off attention against retrieval')
    for ax,met,title in zip(axs,['recall','hit_rate'],['Mean recall@K','Reader hit rate@K']):
        for name,col,label in [('Popularity (positive count)',BLUE,'Popularity'),(m['selected_ranking_model'],TEAL,'64-factor SVD')]:
            v=d[d.model.eq(name)].sort_values('k');ax.plot(v.k,v[met],marker='o',lw=2,color=col,label=label)
        ax.set_xticks([5,10,20]);ax.set_xlabel('K recommendations');ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_title(title);ax.legend()
    save(f,'08_holdout_topk_curves.png')
def coverage(m):
    d=csv('test_ranking_metrics.csv');d=d[(d.cohort=='warm_reachable')&(d.k==10)].set_index('model')
    names=['Popularity (positive count)',m['selected_ranking_model']];v=d.loc[names]
    f,axs=plt.subplots(1,2,figsize=(10.8,5.2));f.subplots_adjust(top=.74,bottom=.16,left=.10,right=.96,wspace=.35)
    header(f,'SVD recommends a broader set of known products','Warm test readers • top 10 • catalog coverage is diversity across readers, not sales or engagement')
    for ax,col,title,fmt in zip(axs,['catalog_coverage','mean_novelty_bits'],['Catalog coverage','Mean novelty (bits)'],[lambda x:f'{x:.2%}',lambda x:f'{x:.2f}']):
        vals=v[col].to_numpy();bars=ax.bar(['Popularity','64-factor SVD'],vals,color=[BLUE,TEAL],width=.58)
        for b,k in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,k+max(vals)*.038,fmt(k),ha='center',fontweight='bold')
        ax.set_ylim(0,max(vals)*1.25);ax.set_title(title)
        if col=='catalog_coverage':ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(f,'09_holdout_coverage_novelty.png')
def cold(m):
    d=csv('test_ranking_metrics.csv');d=d[(d.model==m['selected_ranking_model'])&(d.k==10)]
    p=d[d.cohort=='all_positive'].iloc[0];f,a=plt.subplots(figsize=(10.6,5.0));f.subplots_adjust(top=.73,bottom=.16,left=.22,right=.95)
    header(f,'Cold products limit reachable relevance','All positive test readers • only books with earlier ratings can be recommended')
    w=int(p.reachable_relevant);c=int(p.all_relevant-p.reachable_relevant);a.barh([0],[w],color=TEAL,label='Reachable positives');a.barh([0],[c],left=[w],color=GOLD,label='Cold book positives')
    a.text(w/2,0,f'{w:,}\nreachable',ha='center',va='center',fontweight='bold',color='white');a.text(w+c/2,0,f'{c:,}',ha='center',va='center',fontweight='bold',color='white')
    a.set_yticks([]);a.set_xlabel('Later observed 4–5 star ratings');a.set_xlim(0,p.all_relevant*1.04);a.legend(loc='lower center',bbox_to_anchor=(.5,1.03),ncol=2)
    save(f,'10_cold_book_reachability.png')
def rating(m):
    d=csv('validation_rating_metrics.csv');d=d[d.cohort.eq('warm')].sort_values('rmse')
    f,a=plt.subplots(figsize=(10.8,4.9));f.subplots_adjust(top=.74,bottom=.15,left=.28,right=.94)
    header(f,'Simple rating bias outperforms the tested ALS variants','Separate explicit-star prediction task • validation warm-reader/book RMSE • lower is better')
    y=np.arange(len(d));a.barh(y,d.rmse,color=[TEAL if x else BLUE for x in d.selected],height=.55)
    for i,v in enumerate(d.rmse):a.text(v+.015,i,f'{v:.4f}',va='center')
    a.set_yticks(y,d.model);a.invert_yaxis();a.set_xlim(0,1.10);a.set_xlabel('Root mean squared error (stars)')
    save(f,'11_validation_rating_models.png')
def rating_cohorts():
    d=csv('test_rating_metrics.csv');d=d[d.cohort!='all'];f,a=plt.subplots(figsize=(11,5.1));f.subplots_adjust(top=.74,bottom=.18,left=.11,right=.95)
    header(f,'Rating errors differ by availability of past history','Selected bias predictor • heldout star error by reader/book cold-start status')
    x=np.arange(len(d));w=.30;a.bar(x-w/2,d.rmse,width=w,color=TEAL,label='RMSE');a.bar(x+w/2,d.mae,width=w,color=BLUE,label='MAE')
    a.set_xticks(x,[f'{c.replace("_"," ").title()}\n(n={n:,})' for c,n in zip(d.cohort,d.ratings)]);a.set_ylim(0,1.12);a.set_ylabel('Error in stars');a.legend(loc='upper left');save(f,'12_holdout_rating_errors.png')
def bootstrap():
    d=csv('paired_bootstrap_intervals.csv');f,a=plt.subplots(figsize=(10.8,4.8));f.subplots_adjust(top=.72,bottom=.15,left=.20,right=.95)
    header(f,'Paired warm-reader uncertainty favors personalization','1,000 reader bootstrap replicates • SVD minus popularity • fixed historical predictions')
    y=np.arange(len(d));a.axvline(0,color=GOLD,ls='--');a.errorbar(d.mean_difference,y,xerr=[d.mean_difference-d.ci_low,d.ci_high-d.mean_difference],fmt='o',color=TEAL,ecolor=BLUE,lw=2,capsize=5)
    a.set_yticks(y,d.metric);a.invert_yaxis();a.set_xlabel('Mean metric difference with illustrative 95% interval');save(f,'13_paired_ranking_intervals.png')
def dashboard(m,q):
    d=m['test_warm_ranking'];p=m['test_warm_popularity'];f=plt.figure(figsize=(15,8.2),facecolor=BG)
    f.text(.04,.956,'Product recommendation | personalized book discovery',fontsize=23,fontweight='bold',va='top');f.text(.04,.899,'Goodbooks-10k • real reader ratings • complete earlier-known catalog • 64-factor SVD',fontsize=12,color=MUTED,va='top')
    for j,(lab,v) in enumerate([('Sample ratings',f"{q['sample_ratings']:,}"),('Warm test readers',f"{d['readers']:,}"),('Top-10 hit rate',f"{d['hit_rate']:.2%}"),('Unique recommended',f"{d['unique_recommended_books']:,}")]):
        x=.04+j*.229;f.add_artist(FancyBboxPatch((x,.733),.218,.125,boxstyle='round,pad=.003,rounding_size=.014',facecolor='white',edgecolor='#d0e2e7',transform=f.transFigure));f.text(x+.014,.82,lab,fontsize=11,fontweight='bold',color=MUTED);f.text(x+.014,.76,v,fontsize=24,fontweight='bold',color=TEAL)
    f.text(.075,.67,'Top-10 ranking metrics',fontsize=15,fontweight='bold')
    a=f.add_axes([.075,.24,.46,.39],facecolor=BG);y=np.arange(4);w=.30
    labels=['Precision@10','Recall@10','nDCG@10','Hit rate@10'];fields=['precision','recall','ndcg','hit_rate']
    for off,row,col,label in [(-w/2,p,BLUE,'Popularity'),(w/2,d,TEAL,'64-factor SVD')]:
        vals=[row[x] for x in fields];a.barh(y+off,vals,height=w,color=col,label=label)
        for yy,v in zip(y+off,vals):a.text(v+.005,yy,f'{v:.3f}',va='center',fontsize=10)
    a.set_yticks(y,labels);a.invert_yaxis();a.set_xlim(0,.32);a.set_xlabel('Metric (0–1)');a.legend(loc='lower center',bbox_to_anchor=(.5,-.28),ncol=2)
    f.text(.595,.67,'Catalog breadth',fontsize=15,fontweight='bold')
    b=f.add_axes([.595,.40,.365,.225],facecolor=BG);vals=[p['unique_recommended_books'],d['unique_recommended_books']];bars=b.barh([0,1],vals,color=[BLUE,TEAL],height=.54);b.set_yticks([0,1],['Popularity','64-factor SVD']);b.invert_yaxis();b.set_xlim(0,1000)
    for j,v in enumerate(vals):b.text(v+20,j,f'{v:,}',va='center',fontweight='bold')
    b.set_xlabel('Unique recommended books across readers')
    f.text(.595,.305,'Ranking improves; retrieval is still difficult',fontsize=14,fontweight='bold')
    f.text(.595,.265,f"Hit rate {p['hit_rate']:.1%} → {d['hit_rate']:.1%};\nRecall@10 {d['recall']:.2%} of reachable later likes.",fontsize=12,color=MUTED,va='top')
    f.text(.04,.09,f"Source: {q['source_ratings']:,} ratings / {q['source_books']:,} books. Test: {m['test_ratings']:,} ratings; final known catalog {m['final_catalog_books']:,} books.",fontsize=12,fontweight='bold')
    f.text(.04,.046,'Historic preference benchmark, not purchase, click, revenue or live inventory prediction. Cold readers use popularity; unknown books cannot be ranked.',fontsize=10.5,color=MUTED)
    f.savefig(REPORTS/'product_recommendation_overview.png',dpi=165,bbox_inches='tight',pad_inches=.22,facecolor=BG);plt.close(f)
def main():
    init();m=json.loads((REPORTS/'model_metrics.json').read_text());q=json.loads((REPORTS/'data_quality.json').read_text())
    split(q,csv('split_summary.csv'));distributions();activity();matrix();popularity();compare(m);test_metrics(m);k_curve(m);coverage(m);cold(m);rating(m);rating_cohorts();bootstrap();dashboard(m,q)
    print('Saved 13 detailed figures and overview.')
if __name__=='__main__':main()
