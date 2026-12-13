"""Feature engineering CAUSAL : la valeur à la date t n'utilise que des données <= t."""
import numpy as np
import pandas as pd

# Groupes de features (pour l'ablation)
TECH_FEATURES = ["ma5_ratio", "ma20_ratio", "macd", "rsi", "mom10", "boll_width"]
ALL_FEATURES = [
    "ret", "ret_l1", "ret_l2", "ret_l3", "ret_l4",
    "ma5_ratio", "ma20_ratio", "macd", "rsi", "mom10",
    "vol20", "boll_width", "vol_chg", "vol_ratio",
    "dow_sin", "dow_cos", "month_sin", "month_cos",
]
WARMUP = 30  # premières lignes supprimées (fenêtres / EWM pas encore stables)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construit les features à partir de (Open, High, Low, Close, Volume).

    Retourne un DataFrame (index = dates) avec ALL_FEATURES ; 'ret' (rendement
    log du jour) sert aussi à construire la cible (rendement de t+h).
    """
    close, volume = df["Close"], df["Volume"]
    f = pd.DataFrame(index=df.index)

    f["ret"] = np.log(close / close.shift(1))
    for k in range(1, 5):
        f[f"ret_l{k}"] = f["ret"].shift(k)

    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    f["ma5_ratio"] = close / ma5 - 1
    f["ma20_ratio"] = close / ma20 - 1

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    f["macd"] = (ema12 - ema26) / close

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    f["rsi"] = (100 - 100 / (1 + rs)).fillna(100.0)

    f["mom10"] = close / close.shift(10) - 1
    f["vol20"] = f["ret"].rolling(20).std()
    f["boll_width"] = 4 * close.rolling(20).std() / ma20

    f["vol_chg"] = np.log(volume / volume.shift(1))
    f["vol_ratio"] = volume / volume.rolling(20).mean()

    dow = df.index.dayofweek.values
    month = df.index.month.values
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    f["month_sin"] = np.sin(2 * np.pi * month / 12)
    f["month_cos"] = np.cos(2 * np.pi * month / 12)

    f = f[ALL_FEATURES].replace([np.inf, -np.inf], np.nan)
    f = f.iloc[WARMUP:].dropna()
    return f


def select_uncorrelated(f: pd.DataFrame, train_end: str, threshold: float = 0.9,
                        protected=("ret",)) -> list:
    """Retire les features trop corrélées (|corr| > seuil, glouton, ordre de ALL_FEATURES).

    La corrélation est calculée UNIQUEMENT sur les lignes strictement avant `train_end`
    (période d'entraînement la plus courte de tous les protocoles) -> aucune fuite.
    """
    sub = f.loc[f.index < train_end, list(f.columns)]
    corr = sub.corr().abs()
    keep = []
    for c in f.columns:
        if c in protected or all(corr.loc[c, k] <= threshold for k in keep):
            keep.append(c)
    return keep
