"""Tests anti-fuite et de cohérence. Lancer : pytest -q (depuis projet/)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments import TRAIN_END, VAL_END, fixed_masks, get_features, prepare  # noqa: E402
from src.features import ALL_FEATURES, build_features  # noqa: E402
from src.windows import make_windows, n_windows  # noqa: E402
from src.data import load_ticker  # noqa: E402


def test_window_count_formula():
    for L, T, h in [(8, 3, 1), (2000, 30, 1), (2000, 30, 5), (500, 60, 1)]:
        X = np.random.randn(L, 4)
        r = np.random.randn(L) * 0.01
        Xw, y, idx, _ = make_windows(X, r, T, h)
        assert len(Xw) == len(y) == n_windows(L, T, h) == L - T - h + 1
        assert Xw.shape == (L - T - h + 1, T, 4)


def test_window_example_from_course():
    # L=8, T=3, h=1 -> N=5 ; premier exemple = jours 0,1,2, cible = signe du rendement du jour 3
    r = np.array([1.0, -0.5, 0.3, 0.8, -1.0, 0.2, 0.6, -0.3])
    X = np.arange(16, dtype=float).reshape(8, 2)
    Xw, y, idx, r_h = make_windows(X, r, T=3, h=1)
    assert Xw.shape == (5, 3, 2)
    np.testing.assert_array_equal(Xw[0], X[0:3])
    np.testing.assert_array_equal(y, [1, 0, 1, 1, 0])
    np.testing.assert_allclose(r_h, r[3:])


@pytest.fixture(scope="module")
def df():
    return load_ticker("^GSPC")


def test_features_are_causal(df):
    """Supprimer tout ce qui suit t ne doit pas changer la valeur des features à t."""
    full = build_features(df)
    for cut in [1500, 2500, 3300]:
        part = build_features(df.iloc[:cut])
        common = part.index
        pd.testing.assert_frame_equal(full.loc[common], part, check_exact=False, rtol=1e-7, atol=1e-9)


def test_all_features_present(df):
    assert list(build_features(df).columns) == ALL_FEATURES


def test_scaler_fit_on_train_only(df):
    feat, cols = get_features("^GSPC")
    ds = prepare(feat, cols, T=20, scaler_end=TRAIN_END)
    rows = feat.index < TRAIN_END
    scaled_train = (feat[cols][rows] - feat[cols][rows].mean()) / feat[cols][rows].std(ddof=0)
    # En rebâtissant le scaler à la main sur le train, on retrouve exactement les fenêtres produites
    first = ds["X"][0][-1]
    t0 = ds["t_date"][0]
    np.testing.assert_allclose(first, scaled_train.loc[t0].values, atol=1e-4)
    # la moyenne des lignes du train normalisées est ~0, celle du dataset entier non
    feat_all_mean = ((feat[cols] - feat[cols][rows].mean()) / feat[cols][rows].std(ddof=0)).mean()
    assert np.abs(scaled_train.mean().values).max() < 1e-6
    assert np.abs(feat_all_mean.values).max() > 1e-3


def test_splits_are_chronological(df):
    feat, cols = get_features("^GSPC")
    ds = prepare(feat, cols, T=30, scaler_end=TRAIN_END)
    tr, va, te = fixed_masks(ds)
    assert not (tr & va).any() and not (va & te).any() and not (tr & te).any()
    assert ds["tgt_date"][tr].max() < ds["tgt_date"][va].min()
    assert ds["tgt_date"][va].max() < ds["tgt_date"][te].min()
    assert ds["tgt_date"][tr].max() < TRAIN_END <= ds["tgt_date"][va].min()
    assert ds["tgt_date"][va].max() < VAL_END <= ds["tgt_date"][te].min()
    # chaque cible est strictement après le jour de décision
    assert (ds["tgt_date"] > ds["t_date"]).all()


def test_no_nan_in_windows(df):
    feat, cols = get_features("^GSPC")
    ds = prepare(feat, cols, T=60, scaler_end=TRAIN_END)
    assert np.isfinite(ds["X"]).all()
