"""Fenêtrage : transforme une série (L, F) en exemples X (N, T, F) et cibles y (N,)."""
import numpy as np


def n_windows(L: int, T: int, h: int = 1) -> int:
    """N = L - T - h + 1"""
    return L - T - h + 1


def make_windows(X: np.ndarray, r: np.ndarray, T: int, h: int = 1):
    """X : (L, F) features (déjà normalisées) ; r : (L,) rendements log du jour.

    Pour chaque jour de décision t (T-1 <= t <= L-h-1) :
      entrée = X[t-T+1 .. t]            (T jours, passé + présent)
      cible  = 1 si le rendement cumulé de t+1 .. t+h est > 0, sinon 0.
    Retourne (Xw, y, idx, r_h) avec idx = indices t et r_h = rendement réalisé sur l'horizon.
    """
    L = len(X)
    N = n_windows(L, T, h)
    if N <= 0:
        raise ValueError("Série trop courte pour T et h donnés")
    idx = np.arange(T - 1, T - 1 + N)
    Xw = np.stack([X[t - T + 1: t + 1] for t in idx]).astype(np.float32)
    cs = np.concatenate([[0.0], np.cumsum(r)])  # cs[k] = sum r[0..k-1]
    r_h = cs[idx + h + 1] - cs[idx + 1]         # somme de r[t+1..t+h]
    y = (r_h > 0).astype(np.float32)
    return Xw, y, idx, r_h
