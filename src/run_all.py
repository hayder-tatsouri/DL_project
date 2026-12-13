"""Point d'entrée : reproduit toutes les expériences.

    python -m src.run_all                # tout
    python -m src.run_all --stage select # une seule étape
Étapes : eda, select, wf, ablation, kfold, robust, perm, report
Les résultats bruts sont mis en cache dans report/results/*.pkl.
"""
import argparse
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

from .data import ROOT
from .evaluate import BASELINES, baseline_predict
from .experiments import (DEEP, T_GRID, TRAIN_END, fixed_masks, get_features, prepare, sub)
from .features import TECH_FEATURES
from .train import fit_predict, job

warnings.filterwarnings("ignore")
RES = ROOT / "report" / "results"
NJ = 10
SEEDS = list(range(5))
WF_YEARS = list(range(2017, 2025))   # 8 plis walk-forward annuels (fenêtre croissante)


def save(obj, name):
    RES.mkdir(parents=True, exist_ok=True)
    with open(RES / f"{name}.pkl", "wb") as f:
        pickle.dump(obj, f)


def load(name):
    with open(RES / f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def par(jobs):
    return Parallel(n_jobs=NJ, backend="loky")(jobs)


def aux_of(ds, mask):
    return {k: ds[k][mask] for k in ["y", "tgt_date", "t_date", "r_next", "r_t", "vol"]}


# ------------------------------------------------------------------ A. choix de T + test final
def stage_select():
    t0 = time.time()
    feat, cols = get_features("^GSPC")
    jobs, keys, aux = [], [], {}
    for T in T_GRID:
        ds = prepare(feat, cols, T, TRAIN_END)
        tr, va, te = fixed_masks(ds)
        if T == 30:
            aux = {"val": aux_of(ds, va), "test": aux_of(ds, te), "ds30": ds}
            ds30_masks = (tr, va, te)
        for m in DEEP:
            for s in SEEDS:
                jobs.append(delayed(job)(m, ds["X"][tr], ds["y"][tr], ds["X"][va], ds["y"][va],
                                         [ds["X"][va], ds["X"][te]], s))
                keys.append((m, T, s))
    out = par(jobs)
    raw = {k: o for k, o in zip(keys, out)}
    y_va = aux["val"]["y"]

    # sélection de T : meilleur AUC de VALIDATION moyen sur les seeds (le test n'est jamais regardé ici)
    rows, chosen = [], {}
    for m in DEEP:
        best = (-1, None)
        for T in T_GRID:
            a = [roc_auc_score(y_va, raw[(m, T, s)][0]) for s in SEEDS]
            rows.append({"modèle": m, "T": T, "AUC val (moy)": np.mean(a), "AUC val (std)": np.std(a)})
            if np.mean(a) > best[0]:
                best = (np.mean(a), T)
        chosen[m] = best[1]
    sel = pd.DataFrame(rows)
    sel.to_csv(RES / "selection_T.csv", index=False)

    final = {}
    for m in DEEP:
        T = chosen[m]
        final[m] = {"T": T,
                    "p_val": np.stack([raw[(m, T, s)][0] for s in SEEDS]),
                    "p_test": np.stack([raw[(m, T, s)][1] for s in SEEDS])}
    # baselines (T=30 ; mêmes échantillons de val/test pour tous les T)
    ds, (tr, va, te) = aux["ds30"], ds30_masks
    for b in BASELINES:
        pv = baseline_predict(b, ds["X"][tr], ds["y"][tr], ds["X"][va], ds["r_t"][va])
        pt = baseline_predict(b, ds["X"][tr], ds["y"][tr], ds["X"][te], ds["r_t"][te])
        final[b] = {"T": 1, "p_val": pv[None], "p_test": pt[None]}
    aux.pop("ds30")
    save({"final": final, "aux": aux, "chosen": chosen, "raw": raw}, "split_results")
    print(sel.to_string(index=False))
    print("T choisis :", chosen, f"({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ B. walk-forward
def stage_wf():
    t0 = time.time()
    chosen = load("split_results")["chosen"]
    feat, cols = get_features("^GSPC")
    jobs, keys, meta = [], [], {}
    ds30_cache = {}
    for Y in WF_YEARS:
        start, end = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y + 1}-01-01")
        for m in DEEP:
            T = chosen[m]
            ds = prepare(feat, cols, T, start)             # scaler ajusté sur les lignes < Y-01-01
            tg = ds["tgt_date"]
            tr_idx = np.where(tg < start)[0]
            te = (tg >= start) & (tg < end)
            n_in = int(0.85 * len(tr_idx))                  # validation interne = 15 % les plus récents du train
            a, b = tr_idx[:n_in], tr_idx[n_in:]
            meta[(m, Y)] = aux_of(ds, te)
            for s in SEEDS:
                jobs.append(delayed(job)(m, ds["X"][a], ds["y"][a], ds["X"][b], ds["y"][b], [ds["X"][te]], s))
                keys.append((m, Y, s))
        ds = prepare(feat, cols, 30, start)
        tg = ds["tgt_date"]
        ds30_cache[Y] = (ds, tg < start, (tg >= start) & (tg < end))
    out = par(jobs)
    raw = {k: o[0] for k, o in zip(keys, out)}
    wf = {m: [] for m in DEEP + BASELINES}
    for Y in WF_YEARS:
        for m in DEEP:
            wf[m].append({"fold": Y, "p": np.stack([raw[(m, Y, s)] for s in SEEDS]), **meta[(m, Y)]})
        ds, tr, te = ds30_cache[Y]
        for b in BASELINES:
            p = baseline_predict(b, ds["X"][tr], ds["y"][tr], ds["X"][te], ds["r_t"][te])
            wf[b].append({"fold": Y, "p": p[None], **aux_of(ds, te)})
    save(wf, "wf_results")
    print(f"walk-forward terminé ({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ C. ablations (split fixe)
def stage_ablation():
    t0 = time.time()
    chosen = load("split_results")["chosen"]
    feat, cols = get_features("^GSPC")
    variants = {
        "sans_indicateurs_techniques": ([c for c in cols if c not in TECH_FEATURES], False),
        "winsorisation_1_99": (cols, True),
    }
    jobs, keys, y_te = [], [], None
    for name, (cs, wz) in variants.items():
        for m in ["LSTM", "CNN1D"]:
            ds = prepare(feat, cs, chosen[m], TRAIN_END, winsor=wz)
            tr, va, te = fixed_masks(ds)
            y_te, y_va = ds["y"][te], ds["y"][va]
            for s in range(3):
                jobs.append(delayed(job)(m, ds["X"][tr], ds["y"][tr], ds["X"][va], ds["y"][va],
                                         [ds["X"][va], ds["X"][te]], s))
                keys.append((name, m, s))
    out = par(jobs)
    rows = []
    for (name, m, s), (pv, pt) in zip(keys, out):
        rows.append({"variante": name, "modèle": m, "seed": s,
                     "auc_val": roc_auc_score(y_va, pv), "auc_test": roc_auc_score(y_te, pt)})
    df = pd.DataFrame(rows)
    save(df, "ablation_raw")
    print(df.groupby(["variante", "modèle"])[["auc_val", "auc_test"]].mean())
    print(f"({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ D. K-fold aléatoire (MAUVAIS protocole)
def stage_kfold():
    t0 = time.time()
    feat, cols = get_features("^GSPC")
    T = 30
    ds = prepare(feat, cols, T, pd.Timestamp("2100-01-01"))   # scaler ajusté sur TOUT (faute volontaire)
    X, y = ds["X"], ds["y"]
    kf = KFold(5, shuffle=True, random_state=0)               # mélange aléatoire (faute volontaire)
    jobs, keys = [], []
    rows = []
    for k, (tr_idx, te_idx) in enumerate(kf.split(X)):
        rng = np.random.RandomState(k)
        tr_idx = rng.permutation(tr_idx)
        n_in = int(0.85 * len(tr_idx))
        a, b = tr_idx[:n_in], tr_idx[n_in:]
        for m in ["LSTM", "CNN1D"]:
            jobs.append(delayed(job)(m, X[a], y[a], X[b], y[b], [X[te_idx]], 0))
            keys.append((m, k, te_idx))
        for bname in ["LogReg", "RandomForest"]:
            p = baseline_predict(bname, X[tr_idx], y[tr_idx], X[te_idx], ds["r_t"][te_idx])
            rows.append({"modèle": bname, "fold": k, "auc": roc_auc_score(y[te_idx], p)})
    out = par(jobs)
    for (m, k, te_idx), o in zip(keys, out):
        rows.append({"modèle": m, "fold": k, "auc": roc_auc_score(y[te_idx], o[0])})
    df = pd.DataFrame(rows)
    save(df, "kfold_raw")
    print(df.groupby("modèle")["auc"].agg(["mean", "std"]))
    print(f"({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ E. robustesse (autres actifs)
def stage_robust():
    t0 = time.time()
    tickers = ["^FCHI", "AAPL", "BTC-USD"]
    out_all = {}
    for tk in tickers:
        try:
            feat, cols = get_features(tk)
        except Exception as e:  # données indisponibles
            print("skip", tk, e)
            continue
        ds = prepare(feat, cols, 30, TRAIN_END)
        tr, va, te = fixed_masks(ds)
        if te.sum() < 100 or tr.sum() < 500:
            print("skip", tk, "trop peu de données")
            continue
        jobs, keys = [], []
        for m in ["LSTM", "CNN1D"]:
            for s in range(3):
                jobs.append(delayed(job)(m, ds["X"][tr], ds["y"][tr], ds["X"][va], ds["y"][va], [ds["X"][te]], s))
                keys.append((m, s))
        out = par(jobs)
        res = {}
        for m in ["LSTM", "CNN1D"]:
            res[m] = np.stack([o[0] for (mm, s), o in zip(keys, out) if mm == m])
        for b in BASELINES:
            res[b] = baseline_predict(b, ds["X"][tr], ds["y"][tr], ds["X"][te], ds["r_t"][te])[None]
        out_all[tk] = {"p": res, **aux_of(ds, te), "n_train": int(tr.sum())}
        print(tk, "ok", int(tr.sum()), int(te.sum()))
    save(out_all, "robust_results")
    print(f"({time.time() - t0:.0f}s)")


# ------------------------------------------------------------------ F. importance par permutation
def stage_perm(n_rep=10):
    t0 = time.time()
    sr = load("split_results")
    chosen, final, aux = sr["chosen"], sr["final"], sr["aux"]
    best = max(DEEP, key=lambda m: np.mean([roc_auc_score(aux["val"]["y"], p) for p in final[m]["p_val"]]))
    feat, cols = get_features("^GSPC")
    ds = prepare(feat, cols, chosen[best], TRAIN_END)
    tr, va, te = fixed_masks(ds)
    (pt,), model = fit_predict(best, ds["X"][tr], ds["y"][tr], ds["X"][va], ds["y"][va],
                               [ds["X"][te]], seed=0, return_model=True)
    import torch
    from .train import _predict
    Xte, yte = ds["X"][te], ds["y"][te]
    base = roc_auc_score(yte, _predict(model, Xte))
    rng = np.random.RandomState(0)
    imp = {}
    for j, c in enumerate(cols):
        drops = []
        for _ in range(n_rep):
            Xp = Xte.copy()
            Xp[:, :, j] = Xp[rng.permutation(len(Xp)), :, j]
            drops.append(base - roc_auc_score(yte, _predict(model, Xp)))
        imp[c] = (float(np.mean(drops)), float(np.std(drops)))
    save({"model": best, "T": chosen[best], "base_auc": base, "importance": imp}, "perm_results")
    print(best, "AUC test seed0 =", round(base, 4))
    for c, (m_, s_) in sorted(imp.items(), key=lambda kv: -kv[1][0]):
        print(f"{c:12s} {m_:+.4f} ± {s_:.4f}")
    print(f"({time.time() - t0:.0f}s)")


STAGES = {"select": stage_select, "wf": stage_wf, "ablation": stage_ablation,
          "kfold": stage_kfold, "robust": stage_robust, "perm": stage_perm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    if a.stage in ("all", "eda"):
        from . import eda
        eda.run()
    for name, fn in STAGES.items():
        if a.stage in ("all", name):
            print(f"\n=== {name} ===")
            fn()
    if a.stage in ("all", "report"):
        from . import report
        report.run()


if __name__ == "__main__":
    main()
