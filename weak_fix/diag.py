import sys,numpy as np,json
sys.path.insert(0,'/workspace/shaifali/sweep_run/NeuroTrans-EEG-Seizure')
from seizure.config import load_config
from seizure.data.cache import cache_root
from seizure.data.dataset import WindowStore
from sklearn.metrics import roc_auc_score
cfg=load_config('/workspace/shaifali/sweep_run/NeuroTrans-EEG-Seizure/configs/b200.yaml',['data.data_dir=/workspace/shaifali/chbmit_data','data.cache_dir=/workspace/shaifali/threshold_val/cache','data.neg_files_per_patient=-1','train.compile=false'])
S=WindowStore(cache_root(cfg),None,cfg.data.feat_norm)
F=np.asarray(S.feats); y=S.y.astype(int); pat=np.array(S.patients)[S.pat]
print('feats',F.shape,'channels',S.n_channels,'n_features',S.n_features,'window',S.window_sec,'stride',S.stride_sec)
print(S.channels[:5] if hasattr(S.channels,'__len__') else S.channels)
P=sorted(set(pat)); nb=F.shape[1]//S.n_channels if F.shape[1]%S.n_channels==0 else None; print('blocks per channel',nb)
def z(Fp): return (Fp-np.median(Fp,0))/(np.median(np.abs(Fp-np.median(Fp,0)),0)*1.4826+1e-6)
Z=np.zeros_like(F,dtype=np.float32)
for p in P:
    m=pat==p; Z[m]=z(F[m])
Z=np.clip(Z,-10,10)
bad=['chb14','chb06','chb12','chb13']; ok=['chb01','chb03','chb05','chb09','chb10','chb19']
rng=np.random.default_rng(0)
def per_feat_auc(p):
    m=pat==p; yy=y[m]; 
    if yy.sum()<5: return None
    sub=np.flatnonzero(yy==0); sub=rng.choice(sub,min(len(sub),20000),replace=False); sel=np.r_[np.flatnonzero(yy==1),sub]
    return np.array([roc_auc_score(yy[sel],Z[m][sel][:,k]) for k in range(Z.shape[1])])
A={p:per_feat_auc(p) for p in bad+ok}
# training sign: mean AUC over all OTHER patients' windows is costly; use per-patient AUC of ok group as sign reference
ref=np.mean([A[p] for p in ok],0)
for p in bad+ok:
    a=A[p]; best=np.abs(a-0.5).max(); k=np.abs(a-0.5).argmax()
    sign=np.sign(ref-0.5); aligned=np.where(sign>0,a,1-a)
    print(f"{p}: n_pos={int(y[pat==p].sum())} oracle-best-feature AUC {0.5+best:.3f} (feat {k}); mean AUC of the 10 features the other patients find most informative (sign from them): {np.sort(aligned[np.argsort(-np.abs(ref-0.5))[:10]])[::-1].round(2)[:5]}")
# seizure feature shift: distance between this patient's seizure centroid and pooled other patients' seizure centroid (robust-z units)
cen={p:np.median(Z[(pat==p)&(y==1)],0) for p in bad+ok if (y[pat==p]==1).sum()>0}
for p in bad+ok:
    others=np.median([cen[q] for q in cen if q!=p],0)
    cs=np.corrcoef(cen[p],others)[0,1]; print(p,'seizure-centroid correlation with other patients %.2f'%cs, 'norm %.1f'%np.linalg.norm(cen[p]))
