"""Boucle d'entraînement (BCE, Adam, early stopping sur la validation)."""
import copy

import numpy as np
import torch
import torch.nn as nn

from .models import build_model


def _predict(model, X, bs=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


def fit_predict(name, Xtr, ytr, Xva, yva, eval_sets, seed=0,
                max_epochs=100, patience=10, lr=1e-3, bs=64, weight_decay=1e-5,
                return_model=False):
    """Entraîne un modèle sur (Xtr, ytr), arrêt anticipé sur (Xva, yva).

    Retourne la liste des probabilités P(hausse) pour chaque tableau de `eval_sets`.
    `pos_weight` équilibre les classes dans la perte.
    """
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = build_model(name, Xtr.shape[2])
    pos = float(np.clip(ytr.mean(), 1e-3, 1 - 1e-3))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)
    best, best_state, bad = np.inf, None, 0

    for _ in range(max_epochs):
        model.train()
        perm = rng.permutation(len(Xtr))  # ordre des mini-batchs (pas un shuffle du split temporel)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss = loss_fn(model(Xva_t), yva_t).item()
        if vloss < best - 1e-5:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    preds = [_predict(model, X) for X in eval_sets]
    return (preds, model) if return_model else preds


def job(name, Xtr, ytr, Xva, yva, eval_sets, seed):
    """Fonction picklable pour joblib."""
    return fit_predict(name, Xtr, ytr, Xva, yva, eval_sets, seed)
