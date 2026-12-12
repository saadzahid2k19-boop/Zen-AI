"""Bank-run risk check: the warning signs that sank Silicon Valley Bank, Signature and First Republic in 2023.

The early-warning model learned from 2008-style failures (bad loans, thin capital) and missed all three,
because only a handful of banks have ever failed this way: far too few to train a model on. So this is a
points system with round, simple thresholds instead. Being honest: it was designed after SVB, so how well it
flags SVB proves little. The fair tests are what it says about other banks and other years.

Four signs, each worth 0, 1 or 2 points (8 at most):
  1. Uninsured deposits: money above the $250,000 insurance limit, the first to run when people get nervous
  2. Hidden bond losses compared with equity: losses the bank would have to admit if it had to sell its bonds
  3. Cash cover: cash plus bonds it can sell at market value, compared with the uninsured deposits that could run
  4. Deposits already leaving
"""
import numpy as np
import pandas as pd

SIGNS = {
    "uninsured_deposits": "uninsured deposits, % of deposits",
    "unrealized_losses": "hidden bond losses, % of equity",
    "cash_cover": "cash + sellable bonds, % of uninsured deposits",
    "deposit_outflow": "deposits leaving (worst of: last quarter, last year)",
}
LEVELS = [(5, "High"), (3, "Elevated"), (0, "Low")]


def _points(value, watch, serious, lower_is_worse=False):
    v = np.asarray(value, dtype=float)
    if lower_is_worse:
        pts = np.where(v < serious, 2, np.where(v < watch, 1, 0))
    else:
        pts = np.where(v >= serious, 2, np.where(v >= watch, 1, 0))
    return np.where(np.isnan(v), 0, pts)


def score(df):
    """df needs the columns from zen.features.build(). Returns a table of values, points, total and level."""
    out = pd.DataFrame(index=df.index)
    out["uninsured_deposits"] = df["uninsured_deposits"]
    out["unrealized_losses"] = df["unrealized_losses"]
    uninsured = df["DEPUNINS"].where(df["DEPUNINS"] > 0)
    out["cash_cover"] = 100 * (df["CHBAL"].fillna(0) + df["SCAF"].fillna(0)) / uninsured
    out["deposit_change_1q"] = df["deposit_change_1q"]
    out["deposit_growth_1y"] = df["deposit_growth_1y"]

    out["pts_uninsured"] = _points(out["uninsured_deposits"], 50, 75)
    out["pts_losses"] = _points(out["unrealized_losses"], 25, 50)
    out["pts_cash_cover"] = _points(out["cash_cover"], 50, 25, lower_is_worse=True)
    quarter = np.nan_to_num(out["deposit_change_1q"].to_numpy(dtype=float), nan=0.0)
    year = np.nan_to_num(out["deposit_growth_1y"].to_numpy(dtype=float), nan=0.0)
    out["pts_outflow"] = np.where(quarter <= -10, 2, np.where((quarter <= -5) | (year <= -10), 1, 0))

    out["bank_run_points"] = out[["pts_uninsured", "pts_losses", "pts_cash_cover", "pts_outflow"]].sum(axis=1)
    out["bank_run_level"] = "Low"
    for cut, name in reversed(LEVELS):
        out.loc[out["bank_run_points"] >= cut, "bank_run_level"] = name
    return out
