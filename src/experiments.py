"""Préparation des jeux de données (scaler sans fuite, fenêtres, masques temporels)."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .data import load_ticker
from .features import ALL_FEATURES, build_features, select_uncorrelated
from .windows import make_windows

# Découpage chronologique principal (selon la date de la CIBLE)
TRAIN_END = pd.Timestamp("2020-01-01")   # train : cibles < 2020-01-01
VAL_END = pd.Timestamp("2022-01-01")     # val   : 2020-2021 ; test : >= 2022
CORR_CUTOFF = "2017-01-01"               # la sélection des features n'utilise que des lignes < 2017
T_GRID = [10, 20, 30, 60]
DEEP = ["LSTM", "GRU", "CNN1D", "CNNLSTM"]


def get_features(ticker: str):
    """(feat, cols) : DataFrame de toutes les features causales + liste des colonnes retenues."""
    df = load_ticker(ticker)
    feat = build_features(df)
    cols = select_uncorrelated(feat, CORR_CUTOFF, 0.9)
    return feat, cols


def prepare(feat, cols, T, scaler_end, winsor=False, h=1):
    """Normalise (scaler ajusté sur les lignes < scaler_end SEULEMENT) puis fenêtre.

    Retourne un dict : X (N,T,F), y (N,), t_date (jour de décision), tgt_date (jour de la cible),
    r_next (rendement log réalisé), r_t (rendement du jour de décision), vol (vol20 au jour t).
    """
    Xraw = feat[cols]
    train_rows = Xraw[Xraw.index < scaler_end]
    scaler = StandardScaler().fit(train_rows.values)
    Xs = scaler.transform(Xraw.values)
    if winsor:
        lo, hi = np.percentile(scaler.transform(train_rows.values), [1, 99], axis=0)
        Xs = np.clip(Xs, lo, hi)
    r = feat["ret"].values
    Xw, y, idx, r_h = make_windows(Xs, r, T, h)
    dates = feat.index
    return {
        "X": Xw, "y": y, "t_date": dates[idx], "tgt_date": dates[idx + h],
        "r_next": r_h, "r_t": r[idx], "vol": feat["vol20"].values[idx], "cols": list(cols),
    }


def fixed_masks(ds):
    tg = ds["tgt_date"]
    return tg < TRAIN_END, (tg >= TRAIN_END) & (tg < VAL_END), tg >= VAL_END


def sub(ds, mask):
    return {k: (v[mask] if isinstance(v, (np.ndarray, pd.DatetimeIndex)) else v) for k, v in ds.items()}
