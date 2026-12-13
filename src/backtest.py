"""Backtest long/flat avec frais de transaction.

Signal calculé à la clôture du jour t ; la position est tenue le jour suivant (rendement r_{t+1}).
position_t = 1 si P(hausse)_t > 0.5 sinon 0 ;
rendement stratégie = position_t * R_{t+1} - c * |position_t - position_{t-1}|.
"""
import numpy as np


def backtest(p, r_next_log, cost=0.001, periods_per_year=252, thr=0.5):
    p = np.asarray(p)
    R = np.expm1(np.asarray(r_next_log))          # rendement simple du jour suivant
    pos = (p > thr).astype(float)
    prev = np.concatenate([[0.0], pos[:-1]])
    turn = np.abs(pos - prev)
    strat = pos * R - cost * turn
    return _summary(strat, periods_per_year, n_trades=int(turn.sum())) | {"strat_returns": strat}


def buy_and_hold(r_next_log, periods_per_year=252):
    R = np.expm1(np.asarray(r_next_log))
    return _summary(R, periods_per_year, n_trades=1) | {"strat_returns": R}


def _summary(rets, ppy, n_trades):
    rets = np.asarray(rets, dtype=float)
    equity = np.cumprod(1 + rets)
    n = len(rets)
    ann_ret = equity[-1] ** (ppy / n) - 1 if n else np.nan
    sd = rets.std(ddof=1)
    sharpe = rets.mean() / sd * np.sqrt(ppy) if sd > 0 else np.nan   # r_f = 0
    peak = np.maximum.accumulate(equity)
    mdd = float(((equity - peak) / peak).min())
    return {"ann_return": float(ann_ret), "sharpe": float(sharpe), "max_drawdown": mdd,
            "n_trades": n_trades, "final_equity": float(equity[-1]), "equity": equity}
