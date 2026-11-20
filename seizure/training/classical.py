"""Classical ML baselines on hand-crafted features (RF = the original repo's model, kNN, SVM)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_classical(name: str, seed: int):
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1))
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, probability=True, class_weight="balanced", random_state=seed))
    raise KeyError(name)


def fit_predict_classical(name, store, train_idx, pred_sets, seed, neg_ratio=10, max_train=40000):
    """Train on (all positives + neg_ratio x negatives), return probabilities for every index set in `pred_sets`."""
    rng = np.random.default_rng(seed)
    pos, neg = train_idx[store.y[train_idx] == 1], train_idx[store.y[train_idx] == 0]
    neg = rng.choice(neg, min(len(neg), neg_ratio * len(pos)), replace=False)
    idx = np.concatenate([pos, neg])
    if len(idx) > max_train:
        idx = rng.choice(idx, max_train, replace=False)
    clf = make_classical(name, seed)
    clf.fit(store.feats[idx], store.y[idx])
    return [clf.predict_proba(store.feats[s])[:, 1] for s in pred_sets]
