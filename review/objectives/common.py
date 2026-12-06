"""Shared pieces for the per-objective study (one DRL agent and one tuned rule per reported objective).

Objectives (loss L = -episode P&L, all "lower is better"):
  var     VaR95(L)
  cvar    CVaR95(L)                    (mean loss at or beyond VaR95)
  meanstd -(mean P&L - 1.645 std P&L)  = E[L] + 1.645 Std(L)   (as torch_d4pg/metrics.py, std_coef 1.645)
"""
import numpy as np

from review.retrain import analysis as A

OBJS = ["var", "cvar", "meanstd"]
LABEL = dict(var="VaR95", cvar="CVaR95", meanstd="Mean-Std")
STD_COEF = 1.645
MARKET_FLAGS = ["--market_dir", "../DRL-Hedging-retrain/markets", "--pricing_backend", "adi_trading",
                "--table_dir", "../DRL-Hedging-retrain/pricing_tables"]


def metrics(pnl):
    """pnl: (..., P) episode P&L. Returns {objective: value} (floats for 1-D input, arrays over leading axes)."""
    v, c = A.var_cvar(pnl)
    ms = -(pnl.mean(-1) - STD_COEF * pnl.std(-1))
    if np.ndim(v) == 0:
        return dict(var=float(v), cvar=float(c), meanstd=float(ms))
    return dict(var=v, cvar=c, meanstd=ms)
