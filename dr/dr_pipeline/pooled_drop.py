"""Pooled QWK drop (mean over the 15 model-variant cells) with an image-bootstrap 95% CI. Usage: python3 pooled_drop.py runs|ddrruns  (run from dr/). Written during the Phase-1 number audit; reproduces the pooled drops in Paper A."""
import numpy as np,glob,json,collections
W=(np.arange(5)[:,None]-np.arange(5)[None,:])**2/16.
def q(y,p):
    O=np.bincount(y*5+p,minlength=25).reshape(5,5).astype(float);n=O.sum();E=np.outer(O.sum(1),O.sum(0))/n
    return 1-(W*O).sum()/(W*E).sum()
def run(dr,key):
    rng=np.random.default_rng(0);L={}
    for f in sorted(glob.glob(dr+'/*_s[0-9].json')):
        a=json.load(open(f))['args']
        if a['model']=='hybrid_mnv3_tf':continue
        z=np.load(f.replace('.json','_logits.npz'));L.setdefault((a['model'],a['variant']),[]).append((z['test'].argmax(1),z['ext'].argmax(1),z['y_test'],z['y_ext']))
    first=next(iter(L.values()))[0];nt=len(first[2]);ne=len(first[3])
    IT=rng.integers(0,nt,(2000,nt));IE=rng.integers(0,ne,(2000,ne))
    tot=np.zeros(2000);pt=0
    for k,runs in L.items():
        bt=np.mean([[q(r[2][i],r[0][i]) for i in IT] for r in runs],0);be=np.mean([[q(r[3][i],r[1][i]) for i in IE] for r in runs],0)
        tot+=bt-be;pt+=np.mean([q(r[2],r[0])-q(r[3],r[1]) for r in runs])
    tot/=len(L);print(dr,len(L),pt/len(L),np.percentile(tot,[2.5,97.5]))
import sys;run(sys.argv[1],0)
