"""Métriques de classification, intervalle de confiance bootstrap, baselines."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def classification_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) > thr).astype(int)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "auc": auc,
    }


def conf_matrix(y, p, thr=0.5):
    return confusion_matrix(np.asarray(y).astype(int), (np.asarray(p) > thr).astype(int), labels=[0, 1])


def bootstrap_auc_ci(y, p, n_boot=500, block=10, seed=0):
    """IC 95 % de l'AUC par bootstrap par blocs (les rendements journaliers sont un peu autocorrélés)."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.RandomState(seed)
    n = len(y)
    n_blocks = int(np.ceil(n / block))
    aucs = []
    for _ in range(n_boot):
        starts = rng.randint(0, max(n - block, 1), n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


# ---------------- Baselines ----------------
BASELINES = ["Majority", "SignPersistence", "LogReg", "RandomForest"]


def baseline_predict(name, Xtr, ytr, Xte, r_t_te=None, seed=0):
    """Probabilités P(hausse) d'une baseline.

    Majority        : toujours la classe majoritaire du train (proba constante = taux de hausse du train).
    SignPersistence : demain = signe d'aujourd'hui (r_t_te = rendement du jour de décision).
    LogReg / RF     : sur les features du jour t seulement (dernière ligne de la fenêtre).
    """
    if name == "Majority":
        return np.full(len(Xte), float(ytr.mean()))
    if name == "SignPersistence":
        return (np.asarray(r_t_te) > 0).astype(float)
    A, B = Xtr[:, -1, :], Xte[:, -1, :]
    if name == "LogReg":
        m = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
    elif name == "RandomForest":
        m = RandomForestClassifier(n_estimators=200, max_depth=5, min_samples_leaf=20,
                                   class_weight="balanced", random_state=seed, n_jobs=1)
    else:
        raise ValueError(name)
    m.fit(A, ytr)
    return m.predict_proba(B)[:, 1]
