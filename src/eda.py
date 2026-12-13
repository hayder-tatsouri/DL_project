"""Analyse exploratoire : figures + tableau ADF + équilibre des classes."""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

from .data import ROOT, load_ticker
from .experiments import TRAIN_END, VAL_END, get_features

FIG = ROOT / "report" / "figures"
RES = ROOT / "report" / "results"


def run(ticker="^GSPC"):
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    df = load_ticker(ticker)
    feat, cols = get_features(ticker)
    close = df["Close"]
    ret = np.log(close / close.shift(1)).dropna()

    # 1) Prix + volatilité
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(close.index, close.values, lw=1)
    ax[0].set_title(f"{ticker} : prix de clôture")
    for a, b, c, lab in [(df.index[0], TRAIN_END, "#cfe8cf", "train"), (TRAIN_END, VAL_END, "#ffe7b3", "val"),
                         (VAL_END, df.index[-1], "#f4c2c2", "test")]:
        ax[0].axvspan(a, b, color=c, alpha=0.5, label=lab)
    ax[0].legend(loc="upper left")
    vol = ret.rolling(20).std() * np.sqrt(252)
    ax[1].plot(vol.index, vol.values, lw=1, color="C3")
    ax[1].set_title("Volatilité glissante 20 jours (annualisée)")
    plt.tight_layout()
    plt.savefig(FIG / "eda_prix_volatilite.png", dpi=130)
    plt.close()

    # 2) Histogramme des rendements (queues épaisses)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(ret.values, bins=120, density=True, alpha=0.7)
    x = np.linspace(ret.min(), ret.max(), 400)
    from scipy.stats import norm
    ax.plot(x, norm.pdf(x, ret.mean(), ret.std()), "r", lw=1.2, label="loi normale ajustée")
    ax.set_title("Rendements log journaliers")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / "eda_hist_rendements.png", dpi=130)
    plt.close()

    # 3) ADF
    rows = []
    for name, s in [("Prix (Close)", close), ("log(Prix)", np.log(close)), ("Rendement log", ret)]:
        stat, p, *_ = adfuller(s.dropna().values, autolag="AIC")
        rows.append({"série": name, "ADF stat": stat, "p-value": p,
                     "conclusion": "stationnaire (p<0.05)" if p < 0.05 else "NON stationnaire"})
    adf = pd.DataFrame(rows)
    adf.to_csv(RES / "adf.csv", index=False)

    # 4) Équilibre des classes + stats descriptives
    y = (ret.shift(-1) > 0).dropna().astype(int)
    stats = {
        "n_jours": len(df), "debut": str(df.index[0].date()), "fin": str(df.index[-1].date()),
        "taux_hausse_global": float(y.mean()),
        "taux_hausse_train": float(y[y.index < TRAIN_END].mean()),
        "taux_hausse_val": float(y[(y.index >= TRAIN_END) & (y.index < VAL_END)].mean()),
        "taux_hausse_test": float(y[y.index >= VAL_END].mean()),
        "kurtosis_exces": float(ret.kurt()), "skewness": float(ret.skew()),
        "pire_jour": f"{ret.idxmin().date()} ({ret.min():.3%})",
        "nb_jours_|r|>3sigma": int((np.abs(ret - ret.mean()) > 3 * ret.std()).sum()),
        "features_retenues": ", ".join(cols),
    }
    pd.Series(stats).to_csv(RES / "eda_stats.csv", header=["valeur"])

    # 5) Corrélations des features
    fig, ax = plt.subplots(figsize=(8, 7))
    cm = feat[cols].corr()
    im = ax.imshow(cm.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=8)
    plt.colorbar(im)
    ax.set_title("Corrélation des features")
    plt.tight_layout()
    plt.savefig(FIG / "eda_correlation.png", dpi=130)
    plt.close()
    print(adf.to_string(index=False))
    print(pd.Series(stats).to_string())


if __name__ == "__main__":
    run()
