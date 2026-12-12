"""Turning the FDIC's raw quarterly numbers into warning signs a model can learn from.

Raw dollar amounts don't compare across banks (a $200 billion bank and a $50 million bank), so almost
every warning sign is a ratio: a share of assets, of deposits or of equity. Amounts are in thousands of dollars.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# name: plain-English meaning (shown in results, and later by the assistant)
FEATURES = {
    "log_assets": "size of the bank (log of total assets)",
    "equity_ratio": "equity as % of assets (cushion against losses)",
    "leverage_ratio": "tier 1 leverage ratio (regulators' capital measure)",
    "risk_capital_ratio": "total risk-based capital ratio",
    "roa": "return on assets (profit)",
    "roe": "return on equity",
    "net_interest_margin": "net interest margin",
    "cost_of_funds": "interest paid as % of assets",
    "net_chargeoffs": "loans written off as lost (rate)",
    "noncurrent_loans": "loans not being repaid (rate)",
    "late_30_89": "loans 30-89 days late, % of assets",
    "late_90_plus": "loans 90+ days late, % of assets",
    "nonaccrual": "loans no longer earning interest, % of assets",
    "provision_rate": "money set aside for bad loans, % of assets per year",
    "loans_to_deposits": "loans as % of deposits",
    "loans_to_assets": "loans as % of assets",
    "real_estate_loans": "real estate loans, % of assets",
    "construction_loans": "construction loans, % of assets",
    "multifamily_loans": "apartment-building loans, % of assets",
    "business_loans": "business loans, % of assets",
    "cash": "cash, % of assets",
    "securities": "securities (bonds), % of assets",
    "brokered_deposits": "brokered (hot money) deposits, % of deposits",
    "core_deposits": "core (stable) deposits, % of assets",
    "uninsured_deposits": "uninsured deposits, % of deposits (bank-run risk)",
    "unrealized_losses": "hidden losses on bonds, % of equity (SVB's problem)",
    "asset_growth_1y": "asset growth over the past year, %",
    "loan_growth_1y": "loan growth over the past year, %",
    "deposit_growth_1y": "deposit growth over the past year, %",
    "deposit_change_1q": "deposit change over the past quarter, % (deposits running out)",
}


def _pct(a, b):
    return 100 * a / b.where(b != 0)


def _shifted(df, column, back_key):
    """The value of `column` for the same bank at an earlier quarter (matched by date, not by row order)."""
    earlier = df[["CERT", "REPDTE", column]].rename(columns={"REPDTE": "_k", column: "_v"})
    keys = df[["CERT"]].assign(_k=back_key)
    return keys.merge(earlier, on=["CERT", "_k"], how="left")["_v"].to_numpy()


def build(raw):
    """One row per bank per quarter in, the same rows with warning-sign columns added out."""
    df = raw.sort_values(["CERT", "REPDTE"]).reset_index(drop=True).copy()
    df["CERT"] = df["CERT"].astype(int)
    df["REPDTE"] = df["REPDTE"].astype(int)
    df["DATE"] = pd.to_datetime(df["REPDTE"].astype(str), format="%Y%m%d")
    asset, dep, eq = df["ASSET"], df["DEP"], df["EQ"]
    quarter_no = df["DATE"].dt.month // 3  # income figures are year-to-date, so scale them to a full year

    f = pd.DataFrame(index=df.index)
    f["log_assets"] = np.log10(asset.clip(lower=1))
    f["equity_ratio"] = df["EQV"]
    f["leverage_ratio"] = df["RBC1AAJ"]
    f["risk_capital_ratio"] = df["RBCRWAJ"]
    f["roa"] = df["ROA"]
    f["roe"] = df["ROE"]
    f["net_interest_margin"] = df["NIMY"]
    f["cost_of_funds"] = df["INTEXPY"]
    f["net_chargeoffs"] = df["NTLNLSR"]
    f["noncurrent_loans"] = df["NCLNLSR"]
    f["late_30_89"] = _pct(df["P3ASSET"], asset)
    f["late_90_plus"] = _pct(df["P9ASSET"], asset)
    f["nonaccrual"] = _pct(df["NAASSET"], asset)
    f["provision_rate"] = _pct(df["ELNATR"] * 4 / quarter_no, asset)
    f["loans_to_deposits"] = df["LNLSDEPR"]
    f["loans_to_assets"] = _pct(df["LNLSNET"], asset)
    f["real_estate_loans"] = _pct(df["LNRE"], asset)
    f["construction_loans"] = _pct(df["LNRECONS"], asset)
    f["multifamily_loans"] = _pct(df["LNREMULT"], asset)
    f["business_loans"] = _pct(df["LNCI"], asset)
    f["cash"] = _pct(df["CHBAL"], asset)
    f["securities"] = _pct(df["SC"], asset)
    f["brokered_deposits"] = _pct(df["BRO"], dep)
    f["core_deposits"] = _pct(df["COREDEP"], asset)
    f["uninsured_deposits"] = _pct(df["DEPUNINS"], dep)
    # held-to-maturity bonds: cost minus market value; available-for-sale: the same
    htm_loss = df["SCHA"] - df["SCHF"]
    afs_loss = df["SCAA"] - df["SCAF"]
    known = htm_loss.notna() | afs_loss.notna()
    f["unrealized_losses"] = _pct(htm_loss.fillna(0) + afs_loss.fillna(0), eq).where(known)

    year_ago = df["REPDTE"] - 10000
    quarter_ago = (df["DATE"] - pd.offsets.QuarterEnd(1)).dt.strftime("%Y%m%d").astype(int)
    for name, column in (("asset_growth_1y", "ASSET"), ("loan_growth_1y", "LNLSNET"), ("deposit_growth_1y", "DEP")):
        before = _shifted(df, column, year_ago)
        f[name] = _pct(df[column] - before, pd.Series(before, index=df.index))
    before = _shifted(df, "DEP", quarter_ago)
    f["deposit_change_1q"] = _pct(df["DEP"] - before, pd.Series(before, index=df.index))

    f = f.replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, f], axis=1)


def load_failures(path):
    """{FDIC number: failure date} for banks that failed (not just got help) since 2000."""
    failures = pd.read_csv(path, low_memory=False)
    failures = failures[failures["RESTYPE"].astype(str).str.upper() == "FAILURE"].copy()
    failures["CERT"] = pd.to_numeric(failures["CERT"], errors="coerce")
    failures["DATE"] = pd.to_datetime(failures["FAILDATE"], format="%m/%d/%Y", errors="coerce")
    failures = failures.dropna(subset=["CERT", "DATE"])
    failures = failures[failures["DATE"] >= "2000-01-01"]
    return failures.groupby(failures["CERT"].astype(int))["DATE"].min()


def add_labels(df, failure_dates, years=2):
    """FAILED_SOON = 1 if the bank failed within `years` years after this quarter's report."""
    fail = df["CERT"].map(failure_dates)
    horizon = df["DATE"] + pd.DateOffset(years=years)
    df["FAIL_DATE"] = fail
    df["FAILED_SOON"] = ((fail > df["DATE"]) & (fail <= horizon)).astype(int)
    return df


class Clip(BaseEstimator, TransformerMixin):
    """Caps every column at its 1st and 99th percentile (learned from training years only),
    so a few crazy values (a brand-new bank with 5,000% growth) don't dominate the basic model."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanpercentile(X, 1, axis=0)
        self.high_ = np.nanpercentile(X, 99, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)
