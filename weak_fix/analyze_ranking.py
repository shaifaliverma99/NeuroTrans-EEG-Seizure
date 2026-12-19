"""PREREG_RANKING.md analysis. Usage: python -I analyze_weak.py rf knn svm cnn1d"""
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

F=np.asarray(S.feats).astype(np.float32); Z=np.zeros_like(F)
for p in sorted(set(pat)):
    m=pat==p; med=np.median(F[m],0); mad=np.median(np.abs(F[m]-med),0)*1.4826+1e-6; Z[m]=np.clip((F[m]-med)/mad,-10,10)
A=np.linalg.norm(Z,axis=1)/np.sqrt(Z.shape[1]); del F
LS=[0,0.25,0.5,0.75,1]
def rk(x): r=np.empty(len(x)); r[np.argsort(x,kind='stable')]=np.arange(len(x)); return r/max(len(x)-1,1)
def comb(p,idx,w,L): return (1-L)*rk(smooth(p,idx,w))+L*rk(smooth(A[idx],idx,w))
def choose3(vp,vi,vy,vpat,q,fixed_L=None):
    best=None; pats=sorted(set(vpat))
    for L in LS:
        for w in W:
            sm=np.empty(len(vp))
            for pp in pats:
                m=vpat==pp; sm[m]=comb(vp[m],vi[m],w,L)
            for c in G1:
                s=np.mean([bal(top(sm[vpat==pp],c*q*(vpat==pp).sum()),vy[vpat==pp])[0] for pp in pats])
                if best is None or s>best[3]+1e-12: best=(L,w,c,s)
    return best[:3]
rows=[]
for model in sys.argv[1:]:
    for fj in sorted(glob.glob(f'{RUN}/{model}/seed*/chb*/fold.json')):
        j=json.load(open(fj)); z=np.load(fj.replace('fold.json','preds.npz'))
        q=j['n_train_pos']/j['n_train']; hours=j['event']['hours']
        vi,vp=z['val_idx'],z['val_prob']; vpat=pat[vi]; vy=S.y[vi].astype(bool)
        ti,p,y=z['idx'],z['prob'],z['y'].astype(bool)
        r=dict(model=model,seed=j['seed'],patient=os.path.basename(os.path.dirname(fj)))
        # V2 (L=0)
        best=None; pats=sorted(set(vpat))
        for w_ in W:
            sm=np.empty(len(vp))
            for pp in pats: m=vpat==pp; sm[m]=comb(vp[m],vi[m],w_,0)
            for c_ in G1:
                s=np.mean([bal(top(sm[vpat==pp],c_*q*(vpat==pp).sum()),vy[vpat==pp])[0] for pp in pats])
                if best is None or s>best[2]+1e-12: best=(w_,c_,s)
        w2,c2=best[:2]; sc=comb(p,ti,w2,0); b,s_,f=bal(top(sc,c2*q*len(sc)),y); r.update(b_v2=b,fph_v2=f/hours)
        L3,w3,c3=choose3(vp,vi,vy,vpat,q); sc=comb(p,ti,w3,L3); b,s_,f=bal(top(sc,c3*q*len(sc)),y); r.update(b_v3=b,fph_v3=f/hours,L3=L3,w3=w3,c3=c3)
        r.update(auc_model=roc_auc_score(y,p),auc_A=roc_auc_score(y,smooth(A[ti],ti,9)),auc_mix=roc_auc_score(y,comb(p,ti,9,0.5)))
        rows.append(r)
d=pd.DataFrame(rows); d.to_csv('ranking_per_fold.csv',index=False)
TYPEB=['chb14','chb06','chb12','chb13']; rng=np.random.default_rng(12345)
def cmp(g):
    pp=g.groupby('patient')[['b_v2','b_v3','fph_v2','fph_v3']].mean(); df=(pp.b_v3-pp.b_v2).values
    bs=[rng.choice(df,len(df)).mean() for _ in range(10000)]; lo,hi=np.percentile(bs,[2.5,97.5])
    return df.mean(),lo,hi,(wilcoxon(df).pvalue if np.any(df!=0) else 1.0),int((df>0).sum()),len(df),pp.fph_v2.mean(),pp.fph_v3.mean()
succ=0
for m,g in d.groupby('model'):
    print('==',m)
    for lab,gg in [('all24',g),('typeB',g[g.patient.isin(TYPEB)])]:
        mn,lo,hi,pv,k,n,f2,f3=cmp(gg); ok=lo>0 and f3<=f2
        if lab=='all24': succ+=ok
        print(f" V3 vs V2 {lab:6s} dBAcc {mn:+.3f} [{lo:+.3f},{hi:+.3f}] p={pv:.4f} improved {k}/{n} FP/h {f2:.2f}->{f3:.2f}{'  RULE-PASS' if ok else ''}")
    tb=g[g.patient.isin(TYPEB)].groupby('patient')[['auc_model','auc_A','auc_mix']].mean().round(3)
    print(tb.to_string()); print(' chosen L',g.L3.value_counts().sort_index().to_dict())
print('primary successes',succ,'/ 4 (supported if >=3)')
