"""Tableaux (CSV + markdown) et figures à partir des résultats bruts de run_all."""
import pickle

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from .backtest import backtest, buy_and_hold
from .data import ROOT
from .evaluate import BASELINES, bootstrap_auc_ci, classification_metrics, conf_matrix
from .experiments import DEEP, get_features

RES = ROOT / "report" / "results"
FIG = ROOT / "report" / "figures"
ALL = DEEP + BASELINES
COLORS = {"LSTM": "C0", "GRU": "C1", "CNN1D": "C2", "CNNLSTM": "C3", "Majority": "0.4",
          "SignPersistence": "0.6", "LogReg": "C4", "RandomForest": "C5", "Buy&Hold": "k"}


def _load(name):
    p = RES / f"{name}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def _pm(a, nd=3):
    a = np.asarray(a, float)
    return f"{a.mean():.{nd}f} ± {a.std():.{nd}f}" if len(a) > 1 else f"{a.mean():.{nd}f}"


def _md(df, name):
    df.to_csv(RES / f"{name}.csv", index=False)
    with open(RES / f"{name}.md", "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False))


def _stat_table(P, y, ci=True):
    """P : dict modèle -> tableau (n_seeds, N) de probabilités ; y : cibles. Retourne un DataFrame."""
    rows = []
    for m in ALL:
        if m not in P:
            continue
        p = P[m]
        mets = pd.DataFrame([classification_metrics(y, ps) for ps in p])
        ens = p.mean(0)
        r = {"modèle": m}
        for k in ["accuracy", "balanced_acc", "precision", "recall", "f1", "auc"]:
            r[k] = _pm(mets[k])
        if ci:
            lo, hi = bootstrap_auc_ci(y, ens)
            r["AUC ensemble"] = f"{roc_auc_score(y, ens):.3f}"
            r["IC95% AUC"] = f"[{lo:.3f}, {hi:.3f}]"
            r["0.5 dans l'IC"] = "oui" if lo <= 0.5 <= hi else "non"
        rows.append(r)
    return pd.DataFrame(rows)


def _bt_table(P, r_next, tag):
    rows, curves = [], {}
    for m in ALL:
        if m not in P:
            continue
        p = P[m]
        per = [backtest(ps, r_next) for ps in p]
        ens = backtest(p.mean(0), r_next)
        rows.append({"stratégie": m,
                     "rend. annualisé (ens.)": f"{ens['ann_return']:.2%}",
                     "Sharpe (ens.)": f"{ens['sharpe']:.2f}",
                     "Sharpe (seeds)": _pm([x["sharpe"] for x in per], 2),
                     "max drawdown (ens.)": f"{ens['max_drawdown']:.1%}",
                     "nb trades (ens.)": ens["n_trades"]})
        curves[m] = ens["equity"]
    bh = buy_and_hold(r_next)
    rows.append({"stratégie": "Buy&Hold", "rend. annualisé (ens.)": f"{bh['ann_return']:.2%}",
                 "Sharpe (ens.)": f"{bh['sharpe']:.2f}", "Sharpe (seeds)": "-",
                 "max drawdown (ens.)": f"{bh['max_drawdown']:.1%}", "nb trades (ens.)": 1})
    curves["Buy&Hold"] = bh["equity"]
    return pd.DataFrame(rows), curves


def _plot_curves(curves, dates, title, fname):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for m, eq in curves.items():
        if m in ("Majority", "SignPersistence", "RandomForest"):
            continue
        ax.plot(dates, eq, label=m, color=COLORS.get(m), lw=2 if m == "Buy&Hold" else 1.1)
    ax.set_title(title)
    ax.set_ylabel("capital (départ = 1)")
    ax.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / fname, dpi=130)
    plt.close()


def run():
    FIG.mkdir(parents=True, exist_ok=True)
    sr = _load("split_results")
    out = {}

    # ---- Choix de T
    sel = pd.read_csv(RES / "selection_T.csv")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for m in DEEP:
        s = sel[sel["modèle"] == m]
        ax.errorbar(s["T"], s["AUC val (moy)"], yerr=s["AUC val (std)"], marker="o", label=m, color=COLORS[m])
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.set_xlabel("T (jours)")
    ax.set_ylabel("AUC validation (2020-2021)")
    ax.set_title("Choix de T sur la validation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "choix_T.png", dpi=130)
    plt.close()
    sel["AUC val"] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(sel["AUC val (moy)"], sel["AUC val (std)"])]
    _md(sel[["modèle", "T", "AUC val"]], "table_choix_T")

    # ---- Split fixe : test 2022-2024
    final, aux = sr["final"], sr["aux"]
    y_te = aux["test"]["y"]
    P_te = {m: final[m]["p_test"] for m in ALL}
    t1 = _stat_table(P_te, y_te)
    t1.insert(1, "T", [final[m]["T"] if m in DEEP else "-" for m in t1["modèle"]])
    _md(t1, "table_test_split")
    cm_rows = []
    for m in DEEP:
        cm = conf_matrix(y_te, P_te[m].mean(0))
        cm_rows.append({"modèle": m, "TN": cm[0, 0], "FP": cm[0, 1], "FN": cm[1, 0], "TP": cm[1, 1]})
    _md(pd.DataFrame(cm_rows), "table_confusion_split")
    bt, cur = _bt_table(P_te, aux["test"]["r_next"], "split")
    _md(bt, "table_backtest_split")
    _plot_curves(cur, aux["test"]["tgt_date"], "Backtest long/flat, frais 0,1 % (test 2022-2024)", "equity_split.png")
    out["test_pos_rate"] = float(y_te.mean())

    # ---- Walk-forward
    wf = _load("wf_results")
    if wf is not None:
        def cat(m, key):
            return np.concatenate([f[key] for f in wf[m]], axis=-1)
        y_wf = cat("LSTM", "y")
        P_wf = {m: np.concatenate([f["p"] for f in wf[m]], axis=1) for m in ALL}
        r_wf = cat("LSTM", "r_next")
        d_wf = np.concatenate([f["tgt_date"] for f in wf["LSTM"]])
        vol_wf = cat("LSTM", "vol")
        t2 = _stat_table(P_wf, y_wf)
        _md(t2, "table_wf_pooled")
        # AUC par pli (= par année)
        rows = []
        for m in ALL:
            r = {"modèle": m}
            aucs = []
            for f in wf[m]:
                a = roc_auc_score(f["y"], f["p"].mean(0)) if len(np.unique(f["y"])) == 2 else np.nan
                r[str(f["fold"])] = f"{a:.3f}"
                aucs.append(a)
            r["moy."] = f"{np.nanmean(aucs):.3f}"
            r["std plis"] = f"{np.nanstd(aucs):.3f}"
            r["nb plis AUC>0.5"] = int(np.sum(np.array(aucs) > 0.5))
            rows.append(r)
        _md(pd.DataFrame(rows), "table_wf_folds")
        bt2, cur2 = _bt_table(P_wf, r_wf, "wf")
        _md(bt2, "table_backtest_wf")
        _plot_curves(cur2, d_wf, "Backtest walk-forward 2017-2024, long/flat, frais 0,1 %", "equity_wf.png")
        # calme vs forte volatilité (seuil = médiane de vol20 avant 2017, définition descriptive)
        feat, _ = get_features("^GSPC")
        thr = feat.loc[feat.index < "2017-01-01", "vol20"].median()
        hi = vol_wf > thr
        rows = []
        for m in ALL:
            ens = P_wf[m].mean(0)
            for lab, mk in [("calme (vol20 <= médiane)", ~hi), ("forte volatilité", hi)]:
                met = classification_metrics(y_wf[mk], ens[mk])
                rows.append({"modèle": m, "régime": lab, "n": int(mk.sum()),
                             "AUC": f"{met['auc']:.3f}", "balanced_acc": f"{met['balanced_acc']:.3f}"})
        _md(pd.DataFrame(rows), "table_regimes")
        # barres AUC pondérées
        fig, ax = plt.subplots(figsize=(8, 4))
        ms = [m for m in ALL]
        aucs = [roc_auc_score(y_wf, P_wf[m].mean(0)) for m in ms]
        cis = [bootstrap_auc_ci(y_wf, P_wf[m].mean(0)) for m in ms]
        err = np.array([[a - c[0], c[1] - a] for a, c in zip(aucs, cis)]).T
        ax.bar(range(len(ms)), aucs, yerr=err, color=[COLORS[m] for m in ms], capsize=3)
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=30, ha="right")
        ax.set_ylim(0.4, 0.62)
        ax.set_ylabel("AUC (walk-forward 2017-2024)")
        ax.set_title("AUC et IC 95 % (bootstrap par blocs)")
        plt.tight_layout()
        plt.savefig(FIG / "auc_wf.png", dpi=130)
        plt.close()
        out["wf_pos_rate"] = float(y_wf.mean())

    # ---- Ablations
    ab = _load("ablation_raw")
    if ab is not None:
        rows = []
        for m in ["LSTM", "CNN1D"]:
            T = sr["chosen"][m]
            full_te = [roc_auc_score(y_te, p) for p in final[m]["p_test"]]
            full_va = [roc_auc_score(aux["val"]["y"], p) for p in final[m]["p_val"]]
            rows.append({"modèle": m, "variante": "toutes les features (référence)",
                         "AUC val": _pm(full_va), "AUC test": _pm(full_te)})
            for v, g in ab[ab["modèle"] == m].groupby("variante"):
                rows.append({"modèle": m, "variante": v, "AUC val": _pm(g["auc_val"]), "AUC test": _pm(g["auc_test"])})
        _md(pd.DataFrame(rows), "table_ablation")

    # ---- K-fold aléatoire (mauvais) vs walk-forward
    kf = _load("kfold_raw")
    if kf is not None and wf is not None:
        rows = []
        for m in ["LSTM", "CNN1D", "LogReg", "RandomForest"]:
            k = kf[kf["modèle"] == m]["auc"]
            wfa = roc_auc_score(y_wf, P_wf[m].mean(0))
            tea = roc_auc_score(y_te, P_te[m].mean(0))
            rows.append({"modèle": m, "AUC K-fold aléatoire (FAUX)": _pm(k),
                         "AUC walk-forward 2017-24": f"{wfa:.3f}", "AUC test 2022-24": f"{tea:.3f}",
                         "écart K-fold - walk-forward": f"{k.mean() - wfa:+.3f}"})
        _md(pd.DataFrame(rows), "table_kfold_vs_wf")

    # ---- Robustesse
    rb = _load("robust_results")
    if rb:
        rows = []
        for tk, d in rb.items():
            ppy = 365 if "BTC" in tk else 252
            for m, p in d["p"].items():
                aucs = [roc_auc_score(d["y"], ps) for ps in p if len(np.unique(d["y"])) == 2]
                bt_ = backtest(p.mean(0), d["r_next"], periods_per_year=ppy)
                rows.append({"actif": tk, "modèle": m, "AUC test": _pm(aucs),
                             "Sharpe stratégie": f"{bt_['sharpe']:.2f}",
                             "Sharpe Buy&Hold": f"{buy_and_hold(d['r_next'], ppy)['sharpe']:.2f}"})
        _md(pd.DataFrame(rows), "table_robustesse")

    # ---- Permutation
    pm = _load("perm_results")
    if pm:
        imp = pd.Series({k: v[0] for k, v in pm["importance"].items()}).sort_values()
        err = pd.Series({k: v[1] for k, v in pm["importance"].items()})[imp.index]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(imp.index, imp.values, xerr=err.values, color="C0")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"Importance par permutation ({pm['model']}, T={pm['T']})\nbaisse d'AUC test")
        plt.tight_layout()
        plt.savefig(FIG / "importance_permutation.png", dpi=130)
        plt.close()

    pd.Series(out).to_csv(RES / "report_misc.csv", header=["valeur"])
    print("rapport : tableaux et figures générés dans", RES, "et", FIG)


if __name__ == "__main__":
    run()
