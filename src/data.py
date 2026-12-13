"""Téléchargement (yfinance) et nettoyage causal des données de marché."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def _cache_path(ticker: str) -> Path:
    return DATA_DIR / (ticker.replace("^", "").replace("=", "") + ".csv")


def load_ticker(ticker: str, start: str = "2010-01-01", end: str = "2025-01-01") -> pd.DataFrame:
    """Retourne un DataFrame (Open, High, Low, Close, Volume) indexé par date.

    Les données sont mises en cache dans data/ pour pouvoir relancer hors-ligne.
    `end` est exclusif (yfinance) : 2025-01-01 inclut le 2024-12-31.
    Nettoyage : uniquement forward-fill (jamais de bfill ni d'interpolation,
    qui utiliseraient le futur).
    """
    path = _cache_path(ticker)
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.loc[(df.index >= start) & (df.index < end)]
    # Volume nul = donnée manquante -> NaN, puis ffill (passé uniquement)
    df["Volume"] = df["Volume"].replace(0, np.nan)
    df = df.ffill()
    df = df.dropna()
    return df
