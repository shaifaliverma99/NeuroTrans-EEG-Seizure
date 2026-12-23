import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

def qwk(y, p): return float(cohen_kappa_score(y, p, weights="quadratic", labels=[0, 1, 2, 3, 4]))

def evaluate(y, logits):
    y = np.asarray(y); e = np.exp(logits - logits.max(1, keepdims=True)); pr = e / e.sum(1, keepdims=True)
    p = pr.argmax(1); ref = (y >= 2).astype(int); score = pr[:, 2:].sum(1)
    return dict(qwk=qwk(y, p), macro_f1=float(f1_score(y, p, average="macro", labels=[0, 1, 2, 3, 4], zero_division=0)),
                acc=float((p == y).mean()),
                ref_auc=float(roc_auc_score(ref, score)) if 0 < ref.sum() < len(ref) else float("nan"),
                ref_recall=float(((score >= .5) & (ref == 1)).sum() / max(ref.sum(), 1)))
