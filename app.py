"""
Magnificent 7: How Do Profitability Ratios Move Together?
AC420 Intro to Financial Analytics (Boston University), final project.

Data: Compustat North America Fundamentals Annual, downloaded from WRDS
and saved in this repository as data/mag7_funda.csv.
"""

import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# ---------------------------------------------------------------------------
# Settings: edit these two lines
# ---------------------------------------------------------------------------
GITHUB_URL = "https://github.com/vadimrakitskii/mag7-ratio-correlations"
DATA_DOWNLOADED = "December 2026"  # when you downloaded the file from WRDS

APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "data" / "mag7_funda.csv"
NEEDED_COLS = ["fyear", "sale", "oiadp", "pi", "txt", "ni", "at", "che", "dlc", "dltt", "seq"]

# Each company keeps the same color and marker everywhere in the app
COMPANIES = {
    "AAPL": ("Apple", "#257de0", "circle"),
    "MSFT": ("Microsoft", "#f47230", "square"),
    "GOOGL": ("Alphabet", "#00b894", "diamond"),
    "AMZN": ("Amazon", "#f2a600", "triangle-up"),
    "META": ("Meta", "#ee7fac", "triangle-down"),
    "NVDA": ("NVIDIA", "#008a17", "cross"),
    "TSLA": ("Tesla", "#6a4ce2", "star"),
}
# Compustat's permanent company ID (gvkey) for each company
GVKEYS = {1690: "AAPL", 12141: "MSFT", 160329: "GOOGL", 64768: "AMZN",
          170617: "META", 117768: "NVDA", 184996: "TSLA"}
OLD_TICKERS = {"FB": "META", "GOOG": "GOOGL"}

RATIOS = {
    "roic": "ROIC",
    "net_margin": "Net margin",
    "op_margin": "Operating margin",
    "roa": "ROA",
    "roe": "ROE",
}
RATIO_KEYS = list(RATIOS)

STATUTORY_PRE_2018 = 0.35   # U.S. federal rate before the Tax Cuts and Jobs Act
STATUTORY_FROM_2018 = 0.21  # U.S. federal rate from 2018

# Colors: red = negative correlation, gray = zero, blue = positive
CORR_SCALE = [[0.0, "#9e1f20"], [0.25, "#f08a8a"], [0.5, "#efefef"],
              [0.75, "#6aabf1"], [1.0, "#0f4a96"]]
INK, INK_2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#cfcfcf"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

st.set_page_config(page_title="Mag 7 Ratio Correlations", layout="wide")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_funda(path: str) -> pd.DataFrame:
    """Read the WRDS download and keep one row per company and fiscal year."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in NEEDED_COLS if c not in df.columns]
    if "gvkey" not in df.columns and "tic" not in df.columns:
        missing.append("gvkey or tic")
    if missing:
        raise ValueError("missing columns: " + ", ".join(missing))

    # Keep Compustat's standard rows (WRDS includes these columns in every download)
    standard = {"indfmt": "INDL", "datafmt": "STD", "consol": "C", "popsrc": "D"}
    for col, value in standard.items():
        if col in df.columns:
            df = df[df[col] == value]

    # Label each row with our ticker: by gvkey first, then by Compustat's ticker
    ticker = pd.Series(np.nan, index=df.index, dtype="object")
    if "gvkey" in df.columns:
        ticker = pd.to_numeric(df["gvkey"], errors="coerce").map(GVKEYS)
    if "tic" in df.columns:
        tic = df["tic"].astype(str).str.upper().str.strip().replace(OLD_TICKERS)
        ticker = ticker.fillna(tic)
    df["ticker"] = ticker
    df = df[df["ticker"].isin(COMPANIES)].dropna(subset=["fyear"]).copy()
    df["fyear"] = df["fyear"].astype(int)

    # If a company changed its fiscal year-end, keep the latest row for that year
    sort_cols = ["ticker", "fyear"] + (["datadate"] if "datadate" in df.columns else [])
    df = df.sort_values(sort_cols).drop_duplicates(["ticker", "fyear"], keep="last")
    return df.reset_index(drop=True)


@st.cache_data
def compute_ratios(funda: pd.DataFrame, tax_method: str, balance_method: str) -> pd.DataFrame:
    """Build NOPAT, invested capital and the five ratios (in %) for every firm-year."""
    df = funda.sort_values(["ticker", "fyear"]).copy()

    # Shareholders' equity: seq, or ceq if seq is missing
    df["equity"] = df["seq"].fillna(df["ceq"]) if "ceq" in df.columns else df["seq"]
    df["total_debt"] = df["dlc"].fillna(0) + df["dltt"].fillna(0)
    # Invested capital = debt + equity - cash
    df["invested_capital"] = df["total_debt"] + df["equity"] - df["che"]

    # Tax rate: effective (taxes / pretax income, capped 0-50%) or statutory
    statutory = pd.Series(np.where(df["fyear"] >= 2018, STATUTORY_FROM_2018, STATUTORY_PRE_2018),
                          index=df.index)
    effective = (df["txt"] / df["pi"]).where(df["pi"] > 0).clip(0, 0.5)
    df["tax_rate"] = effective.fillna(statutory) if tax_method == "Effective" else statutory
    # NOPAT = operating profit x (1 - tax rate)
    df["nopat"] = df["oiadp"] * (1 - df["tax_rate"])

    # Average balances need last year's value for the same company
    consecutive = df.groupby("ticker")["fyear"].diff().eq(1)

    def average_balance(col: str) -> pd.Series:
        prior = df.groupby("ticker")[col].shift(1).where(consecutive)
        return (df[col] + prior) / 2

    df["avg_ic"] = average_balance("invested_capital")
    df["avg_assets"] = average_balance("at")
    df["avg_equity"] = average_balance("equity")

    assets = df["avg_assets"] if balance_method == "Average" else df["at"]
    equity_base = df["avg_equity"] if balance_method == "Average" else df["equity"]
    sales = df["sale"].where(df["sale"] > 0)

    # The five ratios. A zero or negative denominator gives a blank, not a number.
    df["roic"] = 100 * df["nopat"] / df["avg_ic"].where(df["avg_ic"] > 0)
    df["net_margin"] = 100 * df["ni"] / sales
    df["op_margin"] = 100 * df["oiadp"] / sales
    df["roa"] = 100 * df["ni"] / assets.where(assets > 0)
    df["roe"] = 100 * df["ni"] / equity_base.where(equity_base > 0)
    df["company"] = df["ticker"].map(lambda t: COMPANIES[t][0])
    return df


def build_sample(ratios: pd.DataFrame, tickers, years, winsorize: bool) -> pd.DataFrame:
    """Keep the selected firm-years that have all five ratios."""
    s = ratios[ratios["ticker"].isin(tickers) & ratios["fyear"].between(*years)]
    s = s.dropna(subset=RATIO_KEYS).copy()
    if winsorize and len(s) >= 10:
        for k in RATIO_KEYS:
            lo, hi = s[k].quantile([0.05, 0.95])
            s[k] = s[k].clip(lo, hi)
    return s


def demean(s: pd.DataFrame) -> pd.DataFrame:
    """Subtract each company's own average, leaving only year-to-year swings."""
    out = s.copy()
    for k in RATIO_KEYS:
        out[k] = s[k] - s.groupby("ticker")[k].transform("mean")
    return out
