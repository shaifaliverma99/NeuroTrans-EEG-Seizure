"""PREREG_WEAK.md analysis. Usage: python -I analyze_weak.py rf knn svm cnn1d"""
import sys, json, glob, os, numpy as np, pandas as pd
sys.path.insert(0,'/workspace/shaifali/sweep_run/NeuroTrans-EEG-Seizure')
from seizure.config import load_config
from seizure.data.cache import cache_root
from seizure.data.dataset import WindowStore
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
RUN='/workspace/shaifali/threshold_val/run/lopo'
cfg=load_config('/workspace/shaifali/sweep_run/NeuroTrans-EEG-Seizure/configs/b200.yaml',
  ['data.data_dir=/workspace/shaifali/chbmit_data','data.cache_dir=/workspace/shaifali/threshold_val/cache','data.neg_files_per_patient=-1','train.compile=false'])
S=WindowStore(cache_root(cfg),None,cfg.data.feat_norm)
pat=np.array(S.patients)[S.pat]; FI=np.asarray(S.file_idx); T0=np.asarray(S.t0)
G0=[1,2,3,4,6]; G1=[1,2,3,4,6,8,12,16]; W=[1,3,5,9]
def smooth(p,idx,w):
    """centred moving mean within runs of the same file; idx sorted ascending (store order)."""
    if w==1: return p
    out=np.empty_like(p,dtype=np.float64); f=FI[idx]
    b=np.r_[0,np.flatnonzero(np.diff(f)!=0)+1,len(p)]
    h=w//2
    for s,e in zip(b[:-1],b[1:]):
        x=p[s:e].astype(np.float64); c=np.r_[0,np.cumsum(x)]; n=e-s; i=np.arange(n)
        lo=np.maximum(i-h,0); hi=np.minimum(i+h+1,n); out[s:e]=(c[hi]-c[lo])/(hi-lo)
    return out
def bal(pred,y):
    tp=(pred&y).sum(); fn=(~pred&y).sum(); tn=(~pred&~y).sum(); fp=(pred&~y).sum()
    return 0.5*(tp/max(tp+fn,1)+tn/max(tn+fp,1)), tp/max(tp+fn,1), fp
def top(p,k):
    k=min(max(int(round(k)),1),len(p)); thr=np.partition(p,-k)[-k]; return p>=thr
def choose(vp,vi,vy,vpat,q,ws,grid):
    best=None
    for w in ws:
        sm=np.empty(len(vp))
        for pp in set(vpat):
            m=vpat==pp; sm[m]=smooth(vp[m],vi[m],w)
        for c in grid:
            s=np.mean([bal(top(sm[vpat==pp],c*q*(vpat==pp).sum()),vy[vpat==pp])[0] for pp in sorted(set(vpat))])
            if best is None or s>best[2]+1e-12: best=(w,c,s)
    return best[:2]
rows=[]
for model in sys.argv[1:]:
    for fj in sorted(glob.glob(f'{RUN}/{model}/seed*/chb*/fold.json')):
        j=json.load(open(fj)); z=np.load(fj.replace('fold.json','preds.npz'))
        q=j['n_train_pos']/j['n_train']; hours=j['event']['hours']
        vi,vp=z['val_idx'],z['val_prob']; vpat=pat[vi]; vy=S.y[vi].astype(bool)
        ti,p,y=z['idx'],z['prob'],z['y'].astype(bool)
        r=dict(model=model,seed=j['seed'],patient=os.path.basename(os.path.dirname(fj)),auroc0=roc_auc_score(y,p))
        for name,(ws,grid) in dict(v0=([1],G0),v1=([1],G1),v2=(W,G1)).items():
            w,c=choose(vp,vi,vy,vpat,q,ws,grid); ps=smooth(p,ti,w)
            b,s,f=bal(top(ps,c*q*len(ps)),y); r.update({f'b_{name}':b,f's_{name}':s,f'fph_{name}':f/hours,f'w_{name}':w,f'c_{name}':c})
            if name=='v2': r['auroc2']=roc_auc_score(y,ps)
        rows.append(r)
d=pd.DataFrame(rows); d.to_csv('weak_per_fold.csv',index=False)
WEAK=['chb15','chb20','chb08','chb17','chb16','chb14','chb06','chb12','chb13']; TYPEB=['chb14','chb06','chb12','chb13']
rng=np.random.default_rng(12345)
def cmp(g,a,b):
    pp=g.groupby('patient')[[f'b_{a}',f'b_{b}',f'fph_{a}',f'fph_{b}']].mean()
    df=(pp[f'b_{a}']-pp[f'b_{b}']).values
    bs=[rng.choice(df,len(df)).mean() for _ in range(10000)]; lo,hi=np.percentile(bs,[2.5,97.5])
    pv=wilcoxon(df).pvalue if np.any(df!=0) else 1.0
    return df.mean(),lo,hi,pv,int((df>0).sum()),len(df),pp[f'fph_{b}'].mean(),pp[f'fph_{a}'].mean()
succ=0
for m,g in d.groupby('model'):
    print(f"== {m}")
    for a,b in [('v2','v0'),('v1','v0'),('v2','v1')]:
        for lab,gg in [('all24',g),('weak9',g[g.patient.isin(WEAK)])]:
            mn,lo,hi,pv,k,n,fb,fa=cmp(gg,a,b)
            ok=(lo>0 and fa<=fb)
            if (a,b,lab)==('v2','v0','all24'): succ+=ok
            print(f" {a} vs {b} {lab:6s} dBAcc {mn:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} improved {k}/{n} FP/h {fb:.2f}->{fa:.2f}{'  RULE-PASS' if ok else ''}")
    tb=g[g.patient.isin(TYPEB)].groupby('patient')[['auroc0','auroc2']].mean()
    print(f" type-B AUROC raw {tb.auroc0.mean():.3f} -> smoothed {tb.auroc2.mean():.3f}; chosen w {g.w_v2.value_counts().sort_index().to_dict()} c {g.c_v2.value_counts().sort_index().to_dict()}")
    print(" mean BAcc v0 %.3f v1 %.3f v2 %.3f"%tuple(g.groupby('patient')[f'b_{v}'].mean().mean() for v in ['v0','v1','v2']))
print("primary successes",succ,"/ 4 (supported if >=3)")
