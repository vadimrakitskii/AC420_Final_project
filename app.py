"""
S&P 500: Do Profitability Ratios Explain Stock Returns?
AC420 Intro to Financial Analytics (Boston University), final project.

Data: Compustat Fundamentals Annual and CRSP S&P 500 membership from WRDS,
pulled with wrds_sp500_extract.py and saved as data/sp500_funda.csv.
"""

import warnings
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
DATA_DOWNLOADED = "December 2026"  # when you downloaded the data from WRDS

APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "data" / "sp500_funda.csv"
NEEDED_COLS = ["gvkey", "fyear", "sale", "oiadp", "pi", "txt", "ni", "at", "che", "dlc", "dltt",
               "seq", "prcc_f", "ajex"]

RATIOS = {
    "roic": "ROIC",
    "net_margin": "Net margin",
    "op_margin": "Operating margin",
    "roa": "ROA",
    "roe": "ROE",
}
RATIO_KEYS = list(RATIOS)
RETURN = "stock_return"   # return over fiscal year t (year-end t-1 to year-end t)
RET_NEXT = "ret_next"      # return over fiscal year t+1 (starts at year-end t)
RET_SKIP = "ret_skip"      # return over fiscal year t+2 (starts 12 months after year-end t)
CHANGES = {k: f"d_{k}" for k in RATIO_KEYS}  # change in each ratio from t-1 to t, in pp
ALL_KEYS = RATIO_KEYS + [RETURN]
LABELS = {**RATIOS, RETURN: "Stock return"}

GICS_SECTORS = {10: "Energy", 15: "Materials", 20: "Industrials", 25: "Consumer Discretionary",
                30: "Consumer Staples", 35: "Health Care", 40: "Financials",
                45: "Information Technology", 50: "Communication Services", 55: "Utilities",
                60: "Real Estate"}
FINANCIAL_SECTORS = ["Financials", "Real Estate"]

STATUTORY_PRE_2018 = 0.35   # U.S. federal rate before the Tax Cuts and Jobs Act
STATUTORY_FROM_2018 = 0.21  # U.S. federal rate from 2018

# Colors: blue = positive, red = negative, orange = a highlighted company
BLUE, RED, ORANGE = "#257de0", "#d93f3f", "#f47230"
CORR_SCALE = [[0.0, "#9e1f20"], [0.25, "#f08a8a"], [0.5, "#efefef"],
              [0.75, "#6aabf1"], [1.0, "#0f4a96"]]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"

st.set_page_config(page_title="S&P 500 Returns vs Ratios", layout="wide")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_data
def load_funda(path: str) -> pd.DataFrame:
    """Read the WRDS file and keep one row per company (gvkey) and fiscal year."""
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in NEEDED_COLS if c not in df.columns]
    if missing:
        raise ValueError("missing columns: " + ", ".join(missing))

    # Keep Compustat's standard rows if those columns are in the file
    standard = {"indfmt": "INDL", "datafmt": "STD", "consol": "C", "popsrc": "D"}
    for col, value in standard.items():
        if col in df.columns:
            df = df[df[col] == value]

    df["gvkey"] = pd.to_numeric(df["gvkey"], errors="coerce")
    df = df.dropna(subset=["gvkey", "fyear"]).copy()
    df["gvkey"] = df["gvkey"].astype(int)
    df["fyear"] = df["fyear"].astype(int)
    df["ticker"] = df["tic"].fillna(df["gvkey"].astype(str)) if "tic" in df.columns else df["gvkey"].astype(str)
    df["company"] = df["conm"].fillna(df["ticker"]) if "conm" in df.columns else df["ticker"]

    # sp500 = 1 when the company was in the S&P 500 at fiscal year-end (no column: keep every row)
    df["sp500"] = pd.to_numeric(df["sp500"], errors="coerce").fillna(0).astype(int) if "sp500" in df.columns else 1
    # GICS sector name from Compustat's gsector code
    if "gsector" in df.columns:
        df["sector"] = pd.to_numeric(df["gsector"], errors="coerce").map(GICS_SECTORS).fillna("Unknown")
    else:
        df["sector"] = "Unknown"

    # If a company changed its fiscal year-end, keep the latest row for that year
    sort_cols = ["gvkey", "fyear"] + (["datadate"] if "datadate" in df.columns else [])
    df = df.sort_values(sort_cols).drop_duplicates(["gvkey", "fyear"], keep="last")
    return df.reset_index(drop=True)


@st.cache_data
def compute_ratios(funda: pd.DataFrame, tax_method: str, balance_method: str) -> pd.DataFrame:
    """NOPAT, invested capital, the five ratios and the annual stock return (all in %)."""
    df = funda.sort_values(["gvkey", "fyear"]).copy()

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

    # Values from last year need the prior fiscal year of the same company
    consecutive = df.groupby("gvkey")["fyear"].diff().eq(1)

    def last_year(col: str) -> pd.Series:
        return df.groupby("gvkey")[col].shift(1).where(consecutive)

    df["avg_ic"] = (df["invested_capital"] + last_year("invested_capital")) / 2
    df["avg_assets"] = (df["at"] + last_year("at")) / 2
    df["avg_equity"] = (df["equity"] + last_year("equity")) / 2

    # One balance convention for all three return ratios (sidebar): average or year-end
    average = balance_method == "Average"
    capital = df["avg_ic"] if average else df["invested_capital"]
    assets = df["avg_assets"] if average else df["at"]
    equity_base = df["avg_equity"] if average else df["equity"]
    sales = df["sale"].where(df["sale"] > 0)

    # The five ratios. A zero or negative denominator gives a blank, not a number.
    df["roic"] = 100 * df["nopat"] / capital.where(capital > 0)
    df["net_margin"] = 100 * df["ni"] / sales
    df["op_margin"] = 100 * df["oiadp"] / sales
    df["roa"] = 100 * df["ni"] / assets.where(assets > 0)
    df["roe"] = 100 * df["ni"] / equity_base.where(equity_base > 0)

    # Annual stock return for the fiscal year: split-adjusted, dividends included
    split_factor = df["ajex"].where(df["ajex"] > 0)
    df["adj_price"] = df["prcc_f"] / split_factor
    dividends = df["dvpsx_f"].fillna(0) if "dvpsx_f" in df.columns else 0
    df[RETURN] = 100 * ((df["adj_price"] + dividends / split_factor) / last_year("adj_price") - 1)

    # Change in each ratio from fiscal year t-1 to t, in percentage points (same company only)
    for k, d in CHANGES.items():
        df[d] = df[k] - last_year(k)

    # Later returns of the same company: fiscal year t+1 and t+2 (consecutive years only)
    nxt = df.groupby("gvkey")["fyear"].shift(-1)
    nxt2 = df.groupby("gvkey")["fyear"].shift(-2)
    df[RET_NEXT] = df.groupby("gvkey")[RETURN].shift(-1).where(nxt == df["fyear"] + 1)
    df[RET_SKIP] = df.groupby("gvkey")[RETURN].shift(-2).where((nxt == df["fyear"] + 1)
                                                                & (nxt2 == df["fyear"] + 2))

    # Market return: equal-weighted average return of the S&P 500 members whose fiscal year
    # covers the same 12 months (same fiscal year and same year-end month). Year-end months
    # with fewer than 20 members use all members of that fiscal year instead.
    if "fyr" in df.columns:
        df["fye_month"] = pd.to_numeric(df["fyr"], errors="coerce").fillna(12).astype(int)
    elif "datadate" in df.columns:
        df["fye_month"] = pd.to_datetime(df["datadate"]).dt.month
    else:
        df["fye_month"] = 12
    members = df[df["sp500"] == 1]
    by_year = members.groupby("fyear")[RETURN].mean()
    cohort = members.groupby(["fyear", "fye_month"])[RETURN].agg(["mean", "count"])
    cohort = cohort.loc[cohort["count"] >= 20, "mean"]

    def market(fiscal_year: pd.Series) -> pd.Series:
        same_window = cohort.reindex(pd.MultiIndex.from_arrays([fiscal_year, df["fye_month"]]))
        return pd.Series(same_window.to_numpy(), index=df.index).fillna(fiscal_year.map(by_year))

    df["mkt_ret"] = market(df["fyear"])
    df["mkt_next"] = market(df["fyear"] + 1)
    df["mkt_skip"] = market(df["fyear"] + 2)
    return df


@st.cache_data
def year_coverage(funda: pd.DataFrame) -> pd.DataFrame:
    """S&P 500 firm-years per fiscal year, and whether each year looks complete.

    Compustat's fiscal year t covers fiscal year-ends from June of t to May of t+1, and a
    company appears only after it files. Only the most recent years can be incomplete. The last
    complete year is the latest one where the file reaches May of t+1 and the year has at least
    90% of the usual number of S&P 500 members; it and every earlier year count as complete.
    """
    members = funda[funda["sp500"] == 1]
    counts = members.groupby("fyear").size()
    last_date = pd.to_datetime(funda["datadate"]).max() if "datadate" in funda.columns else None
    table = pd.DataFrame({"S&P 500 firm-years": counts})
    table["Share of typical year"] = counts / counts.median()
    reaches_may = np.array([last_date is None or last_date >= pd.Timestamp(int(y) + 1, 5, 31)
                            for y in counts.index])
    meets = (table["Share of typical year"] >= 0.9).to_numpy() & reaches_may
    last_ok = counts.index[meets].max() if meets.any() else counts.index.max()
    table["Complete"] = table.index <= last_ok
    table.index.name = "Fiscal year"
    return table


SPEC_EXPLAIN = "Explanatory (changes)"
SPEC_PREDICT = "Predictive (next-year returns)"
SPECS = [SPEC_EXPLAIN, SPEC_PREDICT]
WINDOW_SKIP = "Fiscal year t+2 (no look-ahead)"
WINDOW_NEXT = "Fiscal year t+1 (overlaps reporting)"


def spec_setup(spec: str, window: str) -> dict:
    """Which columns are X and Y in each specification, and how to label them."""
    if spec == SPEC_EXPLAIN:
        return {"spec": spec, "short": "Explanatory", "x": dict(CHANGES), "y": RETURN,
                "mkt": "mkt_ret", "lag": 0, "unit": "pp",
                "x_name": {k: f"Change in {RATIOS[k]}" for k in RATIO_KEYS},
                "x_text": "change in each ratio from fiscal year t-1 to t (pp)",
                "y_text": "over the same fiscal year t"}
    lag = 2 if window == WINDOW_SKIP else 1
    return {"spec": spec, "short": "Predictive", "x": {k: k for k in RATIO_KEYS},
            "y": RET_SKIP if lag == 2 else RET_NEXT, "mkt": "mkt_skip" if lag == 2 else "mkt_next",
            "lag": lag, "unit": "%", "x_name": {k: f"{RATIOS[k]} at year-end t" for k in RATIO_KEYS},
            "x_text": "each ratio's level at fiscal year-end t",
            "y_text": f"over fiscal year t+{lag}"
                      + (" (starts 12 months after year-end t)" if lag == 2 else
                         " (starts at year-end t)")}


def analysis_frame(ratios: pd.DataFrame, setup: dict, years, sectors, exclude_financials: bool,
                   market_adjust: bool, zscore: bool, winsorize: bool, last_complete: int) -> pd.DataFrame:
    """One row per S&P 500 firm-year: the five X variables (named by ratio key) and y."""
    s = ratios[(ratios["sp500"] == 1) & ratios["fyear"].between(*years) & ratios["sector"].isin(sectors)]
    if exclude_financials:
        s = s[~s["sector"].isin(FINANCIAL_SECTORS)]
    # Drop firm-years whose return window ends after the last complete fiscal year
    s = s[s["fyear"] + setup["lag"] <= last_complete]
    a = s[["gvkey", "ticker", "company", "sector", "fyear"]].copy()
    for k, col in setup["x"].items():
        a[k] = s[col]
    a["y"] = s[setup["y"]] - (s[setup["mkt"]] if market_adjust else 0)
    a = a.dropna(subset=RATIO_KEYS + ["y"])
    if winsorize and len(a) >= 20:
        for k in RATIO_KEYS + ["y"]:
            lo, hi = a[k].quantile([0.01, 0.99])
            a[k] = a[k].clip(lo, hi)
    if zscore:
        # Each X relative to the same sector and fiscal year: (value - group mean) / group std dev.
        # Groups with fewer than 5 firms are dropped because their mean and std dev are unreliable.
        a = a[a.groupby(["sector", "fyear"])["y"].transform("size") >= 5].copy()
        for k in RATIO_KEYS:
            group = a.groupby(["sector", "fyear"])[k]
            a[k] = (a[k] - group.transform("mean")) / group.transform("std")
        a = a.replace([np.inf, -np.inf], np.nan).dropna(subset=RATIO_KEYS)
    return a


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def corr_test(x: pd.Series, y: pd.Series, method: str):
    """Correlation and two-sided p-value; blank when there is too little data."""
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.pearsonr(x, y) if method == "Pearson" else stats.spearmanr(x, y)
    return float(res.statistic), float(res.pvalue)


def fixed_effects(a: pd.DataFrame, year_fe: bool, sector_fe: bool) -> np.ndarray:
    """0/1 dummy columns for fiscal years and/or sectors (one category left out of each)."""
    parts = []
    if year_fe:
        parts.append(pd.get_dummies(a["fyear"], drop_first=True, dtype=float))
    if sector_fe:
        parts.append(pd.get_dummies(a["sector"], drop_first=True, dtype=float))
    return pd.concat(parts, axis=1).to_numpy() if parts else np.empty((len(a), 0))


def adjust(a: pd.DataFrame, year_fe: bool = False, sector_fe: bool = False):
    """y and the five X variables after removing the constant and any fixed effects.

    Regressing y on X plus dummies gives the same slopes as regressing these adjusted
    columns on each other (Frisch-Waugh-Lovell), so the dummies never need to be shown.
    Returns the adjusted columns and the number of dummy columns used.
    """
    D = fixed_effects(a, year_fe, sector_fe)
    Z = np.column_stack([np.ones(len(a)), D])
    M = a[RATIO_KEYS + ["y"]].to_numpy(dtype=float)
    M = M - Z @ np.linalg.lstsq(Z, M, rcond=None)[0]
    return pd.DataFrame(M, columns=RATIO_KEYS + ["y"], index=a.index), D.shape[1]


def cluster_meat(scores: np.ndarray, groups) -> tuple:
    """Add up each cluster's scores (X times residual), then take the outer product."""
    sums = pd.DataFrame(scores).groupby(groups).sum().to_numpy()
    return sums.T @ sums, len(sums)


def clustered_cov(X: np.ndarray, e: np.ndarray, bread: np.ndarray, firm, year, k: int) -> tuple:
    """Covariance of the slopes with standard errors clustered by firm and by fiscal year.

    Two-way clustering (Cameron, Gelbach and Miller 2011): firm part + year part - firm-year part.
    Each part gets the usual small-sample correction G/(G-1) x (N-1)/(N-K). With fewer than two
    years in the sample, only firm clustering is possible. Returns the covariance matrix and the
    degrees of freedom for the t-test (number of clusters - 1, using the smaller dimension).
    """
    n = len(e)
    scores = X * e[:, None]
    ways = [(firm, 1), (year, 1), ([firm, year], -1)] if len(np.unique(year)) >= 2 else [(firm, 1)]
    V, clusters = np.zeros_like(bread), []
    for groups, sign in ways:
        meat, g = cluster_meat(scores, groups)
        V += sign * g / (g - 1) * (n - 1) / (n - k) * bread @ meat @ bread
        clusters.append(g)
    values, vectors = np.linalg.eigh(V)
    if values.min() < 0:  # can happen with few years: set negative variances to zero
        V = vectors @ np.diag(np.clip(values, 0, None)) @ vectors.T
    return V, min(clusters[:2]) - 1


def vifs(X: np.ndarray) -> np.ndarray:
    """Variance inflation factor of each column: 1 / (1 - R-squared of it on the other columns)."""
    out = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        if others.shape[1] == 0:
            out.append(1.0)
            continue
        res = X[:, j] - others @ np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        r2 = 1 - (res @ res) / (X[:, j] @ X[:, j])
        out.append(1 / (1 - r2) if r2 < 1 else np.inf)
    return np.array(out)


def regress(a: pd.DataFrame, r: pd.DataFrame, n_fe: int, keys: list) -> dict:
    """OLS of the return on the chosen ratios, with standard errors clustered by firm and year.

    r holds y and X with the constant and fixed effects already removed (see adjust).
    """
    X, y = r[keys].to_numpy(), r["y"].to_numpy()
    n, p = X.shape
    k = 1 + n_fe + p  # constant + dummies + ratios
    bread = np.linalg.pinv(X.T @ X)
    b = bread @ X.T @ y
    e = y - X @ b
    r2 = 1 - (e @ e) / (y @ y)  # share of the (adjusted) return variation the ratios explain
    y_raw = a["y"].to_numpy(dtype=float)
    r2_total = 1 - (e @ e) / ((y_raw - y_raw.mean()) ** 2).sum()  # also counting the fixed effects
    adj_r2 = 1 - (1 - r2) * (n - 1 - n_fe) / (n - k)
    V, df = clustered_cov(X, e, bread, a["gvkey"].to_numpy(), a["fyear"].to_numpy(), k)
    se = np.sqrt(np.diag(V))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / se
    # Joint (Wald) test that all slopes are zero, using the clustered covariance
    wald = float(b @ np.linalg.pinv(V) @ b) / p
    table = pd.DataFrame({"Coefficient": b, "Clustered SE": se, "t-stat": t,
                          "p-value": 2 * stats.t.sf(np.abs(t), df),
                          # Std devs of return per 1 std dev of the ratio, holding the others fixed
                          "Std. coef.": b * X.std(axis=0) / y.std(),
                          "VIF": vifs(X)}, index=[RATIOS[c] for c in keys])
    return {"table": table, "b": b, "r2": r2, "r2_total": r2_total, "adj_r2": adj_r2, "n": n,
            "df": df, "f_p": stats.f.sf(wald, p, df)}


def fama_macbeth(a: pd.DataFrame, keys: list, sector_fe: bool, min_obs: int = 20):
    """Fama-MacBeth: one cross-sectional regression per fiscal year, then average the slopes.

    The t-stat is the average slope divided by its standard error, std dev of the yearly
    slopes / sqrt(number of years). Year effects don't matter here (each year has its own
    intercept); sector fixed effects are applied inside each year when selected.
    """
    slopes, r2s, used = [], [], []
    for year, d in a.groupby("fyear"):
        if len(d) < max(min_obs, 3 * len(keys) + 10):
            continue
        r, n_fe = adjust(d, sector_fe=sector_fe)
        if len(d) - 1 - n_fe - len(keys) < 10:
            continue
        X, y = r[keys].to_numpy(), r["y"].to_numpy()
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        e = y - X @ b
        slopes.append(b)
        r2s.append(1 - (e @ e) / (y @ y))
        used.append(int(year))
    if len(slopes) < 3:
        return None
    B, T = np.array(slopes), len(slopes)
    mean = B.mean(axis=0)
    se = B.std(axis=0, ddof=1) / np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = mean / se
    table = pd.DataFrame({"Avg. slope": mean, "t-stat": t, "p-value": 2 * stats.t.sf(np.abs(t), T - 1)},
                         index=[RATIOS[c] for c in keys])
    return {"table": table, "avg_r2": float(np.mean(r2s)), "years": T,
            "slopes": pd.DataFrame(B, index=used, columns=keys)}


def return_links(a: pd.DataFrame, r: pd.DataFrame, n_fe: int, method: str, sector_fe: bool) -> pd.DataFrame:
    """For each ratio on its own: correlation with the return, pooled and Fama-MacBeth regressions."""
    rows = []
    for k in RATIO_KEYS:
        corr = corr_test(r[k], r["y"], method)[0]
        fit = regress(a, r, n_fe, [k])
        row = fit["table"].iloc[0]
        fm = fama_macbeth(a, [k], sector_fe)
        rows.append({"Ratio": RATIOS[k], "key": k, "Correlation": corr, "Slope": row["Coefficient"],
                     "Clustered SE": row["Clustered SE"], "p-value": row["p-value"],
                     "R-squared": fit["r2"],
                     "FM slope": fm["table"]["Avg. slope"].iloc[0] if fm else np.nan,
                     "FM p-value": fm["table"]["p-value"].iloc[0] if fm else np.nan})
    return pd.DataFrame(rows)


def spec_summary(a: pd.DataFrame, year_fe: bool = False, sector_fe: bool = False,
                 full: bool = False) -> dict:
    """Best single ratio, its R-squared and the R-squared of all five, for one specification.

    With full=True, also the number of ratios significant at 5% (clustered) in the multiple
    regression and the Fama-MacBeth average R-squared.
    """
    if len(a) < 30:
        return {"n": len(a)}
    r, n_fe = adjust(a, year_fe, sector_fe)
    single = {k: regress(a, r, n_fe, [k])["r2"] for k in RATIO_KEYS}
    best = max(single, key=single.get)
    model = regress(a, r, n_fe, RATIO_KEYS)
    out = {"n": len(a), "best": best, "best_r2": single[best], "r2_all": model["r2"],
           "years": (int(a["fyear"].min()), int(a["fyear"].max()))}
    if full:
        fm = fama_macbeth(a, RATIO_KEYS, sector_fe)
        out["n_sig"] = int((model["table"]["p-value"] < 0.05).sum())
        out["fm_r2"] = fm["avg_r2"] if fm else np.nan
    return out


def yearly_correlations(a: pd.DataFrame, method: str, sector_fe: bool = False,
                        min_obs: int = 20) -> pd.DataFrame:
    """Correlation of each ratio with the return, fiscal year by fiscal year."""
    years = sorted(a["fyear"].unique())
    out = pd.DataFrame(index=[RATIOS[k] for k in RATIO_KEYS], columns=years, dtype=float)
    for y in years:
        d = a[a["fyear"] == y]
        if len(d) >= min_obs:
            r = adjust(d, sector_fe=sector_fe)[0]
            for k in RATIO_KEYS:
                out.loc[RATIOS[k], y] = corr_test(r[k], r["y"], method)[0]
    return out


def strength(r: float) -> str:
    if pd.isna(r):
        return "n/a"
    a = abs(r)
    label = ("Very strong" if a >= 0.8 else "Strong" if a >= 0.6 else
             "Moderate" if a >= 0.4 else "Weak" if a >= 0.2 else "Very weak")
    return f"{label} {'positive' if r > 0 else 'negative'}"


def stars(p: float) -> str:
    if pd.isna(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def r2_meaning(r2: float) -> str:
    """Plain-language size of an R-squared for annual stock returns."""
    if r2 < 0.01:
        return "almost none"
    if r2 < 0.05:
        return "a small share"
    if r2 < 0.15:
        return "a modest share"
    return "a large share for stock returns"


def mid_sentence(text: str) -> str:
    """Lower-case the first letter for use mid-sentence, but keep 'ROIC', 'ROA', 'ROE'."""
    return text if text.split()[0].isupper() else text[0].lower() + text[1:]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 460, **layout) -> go.Figure:
    legend = dict(font=dict(color=INK_2)) | layout.pop("legend", {})
    fig.update_layout(
        height=height, template="none", paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=FONT, size=13, color=INK),
        margin=dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=INK)),
        legend=legend, **layout)
    axis = dict(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, automargin=True,
                tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def correlation_bars(links: pd.DataFrame, title: str) -> go.Figure:
    """Horizontal bars: each ratio's correlation with stock returns, blue if positive, red if negative."""
    d = links.iloc[::-1]  # first ratio at the top
    limit = max(0.1, d["Correlation"].abs().max() * 1.3)
    fig = go.Figure(go.Bar(
        x=d["Correlation"], y=d["Ratio"], orientation="h",
        marker=dict(color=[BLUE if r >= 0 else RED for r in d["Correlation"]]),
        text=[f"{r:.2f}{stars(p)}" for r, p in zip(d["Correlation"], d["p-value"])],
        textposition="outside", textfont=dict(color=INK),
        hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    style_fig(fig, height=320, xaxis_title=title, bargap=0.35)
    fig.update_xaxes(range=[-limit, limit], zeroline=True, zerolinewidth=1)
    fig.update_yaxes(showgrid=False)
    return fig


def heatmap(z: pd.DataFrame, limit: float = 1.0, height: int = 300) -> go.Figure:
    """Correlation heatmap with the number printed in each cell."""
    vals = z.to_numpy(dtype=float)
    fig = go.Figure(go.Heatmap(
        z=vals, x=[f"FY{c}" for c in z.columns], y=list(z.index), zmin=-limit, zmax=limit,
        colorscale=CORR_SCALE, xgap=2, ygap=2, hoverongaps=False,
        hovertemplate="%{y}, %{x}<br>r = %{z:.2f}<extra></extra>",
        colorbar=dict(title=dict(text="r"), thickness=12)))
    for i, row in enumerate(z.index):
        for j, col in enumerate(z.columns):
            v = vals[i, j]
            if not np.isnan(v):
                fig.add_annotation(x=f"FY{col}", y=row, text=f"{v:.2f}", showarrow=False,
                                   font=dict(color="white" if abs(v) >= 0.6 * limit else INK, size=12))
    style_fig(fig, height=height)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------------------
# Page header, data and sidebar
# ---------------------------------------------------------------------------
st.title("S&P 500: Do Profitability Ratios Explain Stock Returns?")
st.caption("Regressions of annual stock returns on ROIC, net margin, operating margin, ROA and ROE "
           "for S&P 500 companies: same-year changes (explanatory) and year-end levels (predictive). "
           "Data: Compustat (financials and stock returns) and CRSP (S&P 500 membership) via WRDS.")

if not DATA_PATH.exists():
    st.error("Data file not found. Upload sp500_funda.csv to the data folder of your GitHub "
             "repository (Step 2 of the guide).")
    st.stop()

try:
    funda = load_funda(str(DATA_PATH))
except Exception as exc:  # show a readable message instead of a crash
    st.error(f"Could not read data/sp500_funda.csv: {exc}")
    st.stop()

with st.sidebar:
    st.header("Specification")
    spec = st.radio(
        "What to test", SPECS,
        help="Explanatory: do changes in the ratios from last year to this year line up with this "
             "year's stock return? Predictive: do ratio levels known at year-end help forecast "
             "the stock return in a later year?")
    window = WINDOW_SKIP
    if spec == SPEC_PREDICT:
        window = st.radio(
            "Return window", [WINDOW_SKIP, WINDOW_NEXT],
            help="Annual reports come out about 2 to 3 months after year-end, so a return that "
                 "starts at year-end t partly happens before the ratios are public. The t+2 "
                 "window starts 12 months after year-end t, when every ratio is public.")

    st.header("Ratio settings")
    tax_method = st.radio(
        "Tax rate in NOPAT", ["Effective", "Statutory"],
        help="Effective = income taxes / pretax income (capped at 0-50%; statutory rate used "
             "when pretax income is negative). Statutory = 35% before FY2018, 21% from FY2018.")
    balance_method = st.radio(
        "Balances for ROIC, ROA and ROE", ["Average", "Year-end"],
        help="Average uses (beginning + end of year) / 2 for invested capital, total assets and "
             "equity; year-end uses the end-of-year balance. The same choice applies to all three.")

ratios = compute_ratios(funda, tax_method, balance_method)
members = ratios[ratios["sp500"] == 1].dropna(subset=RATIO_KEYS)
if members.empty:
    st.error("The data file has no S&P 500 firm-years with all five ratios.")
    st.stop()

year_min, year_max = int(members["fyear"].min()), int(members["fyear"].max())
coverage = year_coverage(funda)
complete_years = [int(y) for y in coverage.index[coverage["Complete"]] if year_min <= y <= year_max]
last_complete = max(complete_years) if complete_years else year_max
default_start = max(year_min, last_complete - 9)

with st.sidebar:
    st.header("Sample")
    years = st.slider(
        "Fiscal years (t)", year_min, year_max, (default_start, last_complete),
        help=f"Years of the ratios. Defaults to the last 10 complete fiscal years; FY{last_complete} "
             "is the latest year with nearly all S&P 500 companies reported. In the predictive "
             "test, the last one or two years drop out until their return windows are complete.")
    exclude_financials = st.checkbox(
        "Exclude financials and real estate", value=True,
        help="Banks, insurers and REITs fund themselves with debt as part of their business, so "
             "invested capital and operating margin mean something different for them.")
    sector_options = sorted(set(members["sector"]) -
                            (set(FINANCIAL_SECTORS) if exclude_financials else set()))
    sectors = st.multiselect("Sectors", sector_options, default=sector_options)

    st.header("Analysis settings")
    year_choice = st.radio(
        "Market and year effects", ["Market-adjusted return", "Year fixed effects", "Raw return"],
        help="Market-adjusted subtracts the average return of all S&P 500 stocks over the same "
             "12 months, so a market-wide boom or crash doesn't drive the results. Year fixed "
             "effects give each fiscal year its own intercept in the regression instead. Raw uses "
             "the plain stock return.")
    market_adjust = year_choice == "Market-adjusted return"
    year_fe = year_choice == "Year fixed effects"
    sector_choice = st.radio(
        "Sector adjustment", ["Sector fixed effects", "Z-score within sector and year", "None"],
        help="Margins aren't comparable across sectors (a grocer's 3% net margin is normal, a "
             "software firm's would be weak). Sector fixed effects give each GICS sector its own "
             "intercept. Z-scores measure each ratio against the same sector in the same year, "
             "in standard deviations.")
    sector_fe = sector_choice == "Sector fixed effects"
    zscore = sector_choice == "Z-score within sector and year"
    method = st.radio("Correlation method", ["Pearson", "Spearman"],
                      help="Pearson measures straight-line co-movement. Spearman uses ranks, "
                           "so extreme values matter less.")
    winsorize = st.checkbox("Winsorize at 1st / 99th percentile", value=True,
                            help="Caps extreme values (for example, ROE of firms with tiny equity) "
                                 "so a few outliers don't drive the regressions.")
    st.caption(f"Data: {funda['gvkey'].nunique():,} companies, FY{funda['fyear'].min()} to "
               f"FY{funda['fyear'].max()}. Only years when a company was in the S&P 500 are analyzed.")

if not sectors:
    st.info("Pick at least one sector in the sidebar.")
    st.stop()


def frame_for(spec_name: str, year_range=None) -> pd.DataFrame:
    """Analysis sample for a specification with the current sidebar settings."""
    return analysis_frame(ratios, spec_setup(spec_name, window), year_range or years, sectors,
                          exclude_financials, market_adjust, zscore, winsorize, last_complete)


setup = spec_setup(spec, window)
if zscore:  # X is measured in standard deviations from the sector-year average
    setup |= {"unit": "SD", "x_name": {k: f"{v} (z-score)" for k, v in setup["x_name"].items()}}
sample = frame_for(spec)
if len(sample) < 30:
    st.info("Fewer than 30 firm-years match these filters. Widen the year range or add sectors."
            + (f" In the predictive test, ratios from FY{last_complete - setup['lag'] + 1} on have no "
               "complete return window yet." if setup["lag"] else ""))
    st.stop()

resid, n_fe = adjust(sample, year_fe, sector_fe)
return_label = "Market-adjusted return" if market_adjust else "Stock return"
adjustments = [year_choice.lower() if year_choice != "Raw return" else "raw returns",
               sector_choice.lower() if sector_choice != "None" else "no sector adjustment"]
adjust_text = "Adjustments: " + "; ".join(adjustments) + "."
y_label = f"{return_label}, FY t" + (f"+{setup['lag']}" if setup["lag"] else "")
x_unit = setup["unit"]
sample_years = (int(sample["fyear"].min()), int(sample["fyear"].max()))

k1, k2, k3, k4 = st.columns(4)
k1.metric("Firm-years in sample", f"{len(sample):,}")
k2.metric("Companies", f"{sample['gvkey'].nunique():,}")
k3.metric("Fiscal years (t)", f"{sample_years[0]}-{sample_years[1]}")
k4.metric(f"Median {return_label.lower()}", f"{sample['y'].median():.1f}%")

tabs = st.tabs(["Stock returns", "Regression explorer", "Ratio trends", "Data",
                "Concepts & help", "Sources & AI", "Source code"])


# ---------------------------------------------------------------------------
# Tab 1: Stock returns
# ---------------------------------------------------------------------------
with tabs[0]:
    # Side-by-side summary of the two specifications (same sidebar settings for both)
    st.subheader("Two ways to test the link")
    st.caption(f"Both use the same sidebar settings. {adjust_text} R² is the share of the "
               "variation in returns that the ratios explain"
               + (" beyond the fixed effects." if n_fe else "."))
    summaries = {}
    for column, name in zip(st.columns(2, gap="large"), SPECS):
        su = spec_setup(name, window)
        summ = spec_summary(sample if name == spec else frame_for(name), year_fe, sector_fe)
        summaries[name] = summ
        with column.container(border=True):
            st.markdown(f"**{name}**" + ("  \n:blue[Shown below]" if name == spec else
                                         "  \n:gray[Switch in the sidebar to see details]"))
            st.caption(f"X: {su['x_text']}. Y: {return_label.lower()} {su['y_text']}.")
            if summ["n"] < 30:
                st.info("Fewer than 30 firm-years for this specification with these settings.")
                continue
            c1, c2, c3 = st.columns(3)
            c1.metric("Best single ratio", RATIOS[summ["best"]])
            c2.metric("Its R²", f"{summ['best_r2']:.3f}")
            c3.metric("R² of all five", f"{summ['r2_all']:.3f}")
            st.caption(f"{summ['n']:,} firm-years, FY{summ['years'][0]} to FY{summ['years'][1]} (t).")
    e, p = summaries[SPEC_EXPLAIN], summaries[SPEC_PREDICT]
    if e["n"] >= 30 and p["n"] >= 30:
        st.markdown(
            f"All five ratios together explain **{e['r2_all']:.1%}** of the variation in returns in "
            f"the explanatory test and **{p['r2_all']:.1%}** in the predictive test. "
            + ("Changes in profitability line up with the same year's return much better than "
               "known ratio levels predict later returns. That is what we expect if prices react to "
               "news about profitability as it arrives and quickly reflect public information."
               if e["r2_all"] > p["r2_all"] else
               "Here the known ratio levels predict later returns at least as well as changes explain "
               "same-year returns, which would be unusual. Check whether a few years drive it."))

    st.divider()
    links = return_links(sample, resid, n_fe, method, sector_fe)
    model = regress(sample, resid, n_fe, RATIO_KEYS)
    fm = fama_macbeth(sample, RATIO_KEYS, sector_fe)
    r2, adj_r2 = model["r2"], model["adj_r2"]
    best = links.loc[links["R-squared"].idxmax()]
    names = setup["x_name"]
    display = {RATIOS[k]: names[k] for k in RATIO_KEYS}  # "ROA" -> "Change in ROA", etc.

    st.subheader(f"How each ratio relates to stock returns: {setup['short'].lower()} test")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.caption(f"{method} correlation between the {setup['x_text']} and the "
                   f"{return_label.lower()} {setup['y_text']}. n = {len(sample):,} firm-years. "
                   "Stars show the p-value of the regression slope with standard errors clustered "
                   "by firm and year: * p<0.10, ** p<0.05, *** p<0.01.")
        st.plotly_chart(correlation_bars(links.assign(Ratio=links["Ratio"].map(display)),
                                         f"Correlation with {return_label.lower()} (r)"), theme=None)
    with right:
        st.subheader("Key findings")
        ranked = links.reindex(links["Correlation"].abs().sort_values(ascending=False).index)
        top, low = ranked.iloc[0], ranked.iloc[-1]
        sig = int((links["p-value"] < 0.05).sum())
        st.markdown(
            f"- **Strongest link to stock returns:** {names[top['key']]} "
            f"(r = {top['Correlation']:.2f}, {strength(top['Correlation']).lower()}).\n"
            f"- **Weakest link:** {names[low['key']]} (r = {low['Correlation']:.2f}).\n"
            f"- **{sig} of 5** ratios are significantly related to returns at the 5% level "
            "(standard errors clustered by firm and year).\n"
            f"- **Best single ratio:** {names[best['key']]} explains {best['R-squared']:.1%} of the "
            f"variation in returns on its own (R²).\n"
            f"- **All five together** explain {r2:.1%} (R² of the multiple regression below).")

    unit_help = f"Percentage points of return per 1 {x_unit} of the X variable"
    st.markdown("**Each ratio on its own: pooled regression and Fama-MacBeth**")
    st.dataframe(links.drop(columns="key").assign(Ratio=links["Ratio"].map(display)),
                 hide_index=True, column_config={
        "Correlation": st.column_config.NumberColumn(format="%.3f"),
        "Slope": st.column_config.NumberColumn(format="%.3f", help=unit_help),
        "Clustered SE": st.column_config.NumberColumn(
            format="%.3f", help="Standard error clustered by firm and by fiscal year"),
        "p-value": st.column_config.NumberColumn(format="%.4f", help="Pooled slope, clustered SE"),
        "R-squared": st.column_config.NumberColumn(format="%.3f"),
        "FM slope": st.column_config.NumberColumn(
            format="%.3f", help="Fama-MacBeth: average of the slopes from one regression per year"),
        "FM p-value": st.column_config.NumberColumn(format="%.4f")})

    st.divider()
    st.subheader("Multiple regression: stock return on all five ratios")
    effects = ((r" + \text{year}_t" if year_fe else "") + (r" + \text{sector}_s" if sector_fe else ""))
    if spec == SPEC_EXPLAIN:
        st.latex(r"\text{Return}_{i,t} = \alpha + \beta_1 \Delta ROIC_{i,t} + \beta_2 \Delta NM_{i,t} + "
                 r"\beta_3 \Delta OM_{i,t} + \beta_4 \Delta ROA_{i,t} + \beta_5 \Delta ROE_{i,t}"
                 + effects + r" + \varepsilon_{i,t}")
    else:
        lag = setup["lag"]
        st.latex(rf"\text{{Return}}_{{i,t+{lag}}} = \alpha + \beta_1 ROIC_{{i,t}} + \beta_2 NM_{{i,t}} + "
                 rf"\beta_3 OM_{{i,t}} + \beta_4 ROA_{{i,t}} + \beta_5 ROE_{{i,t}}"
                 + effects + rf" + \varepsilon_{{i,t+{lag}}}")
    st.caption(adjust_text
               + (" Year and sector terms are fixed effects: a separate intercept for each fiscal year "
                  "or sector, so only differences within the same year or sector count." if n_fe else "")
               + (" Each ratio is a z-score within its sector and year." if zscore else ""))
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("R-squared", f"{r2:.3f}")
    m2.metric("Adjusted R-squared", f"{adj_r2:.3f}")
    m3.metric("Observations", f"{model['n']:,}")
    m4.metric("Joint test p-value", "<0.001" if model["f_p"] < 0.001 else f"{model['f_p']:.3f}",
              help="Wald test that all five slopes are zero, using the clustered standard errors")
    m5.metric("Fama-MacBeth avg. R²", f"{fm['avg_r2']:.3f}" if fm else "n/a",
              help="Average R² of the yearly cross-sectional regressions")

    # Pooled results next to Fama-MacBeth results, then the multicollinearity checks
    both = model["table"][["Coefficient", "Clustered SE", "t-stat", "p-value"]].copy()
    if fm:
        both[["FM avg. slope", "FM t-stat", "FM p-value"]] = fm["table"].to_numpy()
    both[["Std. coef.", "VIF"]] = model["table"][["Std. coef.", "VIF"]]
    st.dataframe(both.rename(index=display), column_config={
        "Coefficient": st.column_config.NumberColumn(
            format="%.3f", help="Pooled OLS slope: pp of return per 1 unit of X, others held fixed"),
        "Clustered SE": st.column_config.NumberColumn(
            format="%.3f", help="Standard error clustered by firm and by fiscal year"),
        "t-stat": st.column_config.NumberColumn(format="%.2f"),
        "p-value": st.column_config.NumberColumn(format="%.3f"),
        "FM avg. slope": st.column_config.NumberColumn(
            format="%.3f", help="Fama-MacBeth: average of the slopes from one regression per year"),
        "FM t-stat": st.column_config.NumberColumn(format="%.2f"),
        "FM p-value": st.column_config.NumberColumn(format="%.3f"),
        "Std. coef.": st.column_config.NumberColumn(
            format="%.3f", help="Change in return, in standard deviations, when the ratio rises "
                                "by one standard deviation and the other ratios stay fixed"),
        "VIF": st.column_config.NumberColumn(
            format="%.1f", help="Variance inflation factor: above 5 to 10 means the ratio is "
                                "largely explained by the other four")})
    st.caption("Left: pooled regression over all firm-years, standard errors clustered by firm and "
               "by fiscal year. Middle: Fama-MacBeth, one regression per fiscal year, "
               + (f"averaged over {fm['years']} years; the t-stat uses how much the slope varies "
                  "from year to year" if fm else "not available (needs at least 3 years with 25+ firms)")
               + (" (sector fixed effects applied within each year)" if fm and sector_fe else "")
               + ". Right: standardized coefficients and variance inflation factors (VIF).")

    if n_fe:
        st.caption(f"R² counts only what the ratios explain beyond the fixed effects (within R²). "
                   f"Counting the fixed effects too, the model explains {model['r2_total']:.1%} of "
                   f"the variation in {return_label.lower()}s.")
    st.markdown("**What the R² tells us**")
    f_text = "below 0.001" if model["f_p"] < 0.001 else f"{model['f_p']:.3f}"
    gain = r2 - best["R-squared"]
    sig_names = [names[k] for k in RATIO_KEYS if model["table"].loc[RATIOS[k], "p-value"] < 0.05]
    high_vif = [names[k] for k in RATIO_KEYS if model["table"].loc[RATIOS[k], "VIF"] > 5]
    vif_text = (f"{', '.join(high_vif)} {'has' if len(high_vif) == 1 else 'have'} a VIF above 5: "
                "the ratios move closely together (multicollinearity), " if high_vif else
                "All VIFs are below 5, so multicollinearity is limited, but ratios still overlap, ")
    fm_sig = [names[k] for k in RATIO_KEYS if fm and fm["table"].loc[RATIOS[k], "p-value"] < 0.05]
    fm_text = (f"- **Fama-MacBeth:** across {fm['years']} yearly regressions the ratios explain "
               f"{fm['avg_r2']:.1%} of returns on average. Significant at 5%: "
               f"{', '.join(fm_sig) if fm_sig else 'none'}. A ratio that is significant in both the "
               "pooled and the Fama-MacBeth results is a sturdier finding.\n" if fm else "")
    what = ("this year's changes in the five ratios" if spec == SPEC_EXPLAIN
            else "the five ratio levels known at year-end")
    st.markdown(
        f"- **R² = {r2:.3f}.** Together, {what} explain **{r2:.1%}** of the "
        f"differences in {return_label.lower()}s across these S&P 500 firm-years, which is "
        f"{r2_meaning(r2)}. The other **{1 - r2:.1%}** comes from things the ratios don't "
        "measure: news and earnings surprises, changing expectations, risk, interest rates "
        "and market-wide moves.\n"
        f"- **Adjusted R² = {adj_r2:.3f}.** It lowers R² to account for the number of variables. "
        + ("It is close to R², so using five variables doesn't inflate the fit.\n" if adj_r2 >= 0.8 * r2
           else "It is well below R², so part of the fit is noise.\n") +
        f"- **The best single ratio, {names[best['key']]}, has R² = {best['R-squared']:.3f}.** "
        f"Adding the other four raises R² by {100 * gain:.1f} percentage points"
        + (", so they add little new information.\n" if gain < 0.01 else ".\n") +
        f"- **Joint test p-value {f_text}.** It tests whether all five coefficients are zero at once, "
        "using the clustered standard errors. A small value means the ratios jointly explain some "
        "of the variation, even if the share is small.\n"
        f"- **Individually significant at 5% (clustered):** "
        f"{', '.join(sig_names) if sig_names else 'none'}. " + vif_text +
        "so a single coefficient can change sign or lose significance even when the group matters. "
        "Use the one-ratio table above to judge each ratio on its own.\n"
        + fm_text +
        "- **Context:** in finance, an R² of a few percent for annual returns is normal. Prices "
        "react to new information, and much of a firm's profitability is already expected and "
        "priced in (Lectures 15 to 17).")

    st.divider()
    st.subheader("Does the link hold every year?")
    by_year = yearly_correlations(sample, method, sector_fe)
    if by_year.notna().any().any():
        limit = max(0.3, float(np.nanmax(np.abs(by_year.to_numpy(dtype=float)))))
        st.caption(f"{method} correlation between each X variable and the {return_label.lower()}, "
                   "computed separately for each fiscal year t (years with at least 20 firms).")
        st.plotly_chart(heatmap(by_year.rename(index=display), limit=limit), theme=None)
        by_year = by_year.rename(index=display)
        positive = (by_year > 0).sum(axis=1)
        counted = by_year.notna().sum(axis=1)
        st.caption("Years with a positive correlation: " +
                   ", ".join(f"{n} {positive[n]} of {counted[n]}" for n in by_year.index) +
                   ". A link that flips sign from year to year is not a reliable signal.")
    else:
        st.info("Not enough firms per year to compute yearly correlations.")

    st.divider()
    st.subheader("Robustness: all available years, including the 2008 crisis")
    full_range = (year_min, year_max)
    crisis = {2008, 2009}
    rows = []
    for name in SPECS:
        lag = spec_setup(name, window)["lag"]
        everything = frame_for(name, full_range)
        periods = {"Selected years": frame_for(name),
                   "All available years": everything,
                   "All years, without FY2008-09 returns":
                       everything[~(everything["fyear"] + lag).isin(crisis)]}
        for period, frame in periods.items():
            res = spec_summary(frame, year_fe, sector_fe, full=True)
            row = {"Specification": name.split(" (")[0], "Sample": period,
                   "Years (t)": f"{res['years'][0]}-{res['years'][1]}" if "years" in res else "-",
                   "Firm-years": res["n"]}
            if "best" in res:
                row |= {"Best single ratio": RATIOS[res["best"]], "Its R²": res["best_r2"],
                        "R² of all five": res["r2_all"], "FM avg. R²": res["fm_r2"],
                        "Significant at 5% (pooled)": f"{res['n_sig']} of 5"}
            rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        "Firm-years": st.column_config.NumberColumn(format="localized"),
        **{c: st.column_config.NumberColumn(format="%.3f") for c in ["Its R²", "R² of all five", "FM avg. R²"]}})
    incomplete = [int(y) for y in coverage.index[~coverage["Complete"]] if y > last_complete]
    st.caption(
        "Same sidebar settings, different years. 'All available years' runs from the first year with "
        "every ratio, the return and (for changes) last year's ratio, through the last complete "
        f"fiscal year, FY{last_complete}, so it includes the 2008 financial crisis. "
        + (f"FY{', FY'.join(map(str, incomplete))} {'is' if len(incomplete) == 1 else 'are'} left out "
           "because not every company has reported yet (see the Data tab). " if incomplete else "")
        + "The last row drops firm-years whose return falls in FY2008 or FY2009. If the R² values and "
        "the best ratio stay similar across rows, the result doesn't depend on the period chosen.")


# ---------------------------------------------------------------------------
# Tab 2: Regression explorer
# ---------------------------------------------------------------------------
with tabs[1]:
    c1, c2 = st.columns(2)
    x_key = c1.selectbox("Explanatory variable (X)", RATIO_KEYS, index=3,
                         format_func=lambda k: setup["x_name"][k])
    tickers = sorted(sample["ticker"].astype(str).unique())
    highlight = c2.selectbox("Highlight a company (type its ticker)", ["None"] + tickers)

    x_name = setup["x_name"][x_key]
    d = sample.assign(px=resid[x_key] + sample[x_key].mean(), py=resid["y"] + sample["y"].mean())
    fit = regress(sample, resid, n_fe, [x_key])
    slope, p_val, fit_r2 = fit["b"][0], fit["table"]["p-value"].iloc[0], fit["r2"]
    corr = corr_test(resid[x_key], resid["y"], "Pearson")[0]
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Slope", f"{slope:.3f}")
    m2.metric("R-squared", f"{fit_r2:.3f}")
    m3.metric("Correlation r", f"{corr:.3f}")
    m4.metric("p-value (clustered)", "<0.001" if p_val < 0.001 else f"{p_val:.3f}",
              help="Standard errors clustered by firm and by fiscal year")
    m5.metric("Observations", f"{len(d):,}")

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=d["px"], y=d["py"], mode="markers", name="S&P 500 firm-years",
        marker=dict(color=BLUE, size=6, opacity=0.35),
        customdata=np.stack([d["ticker"], d["fyear"]], axis=-1),
        hovertemplate=(f"<b>%{{customdata[0]}}</b> FY%{{customdata[1]}}<br>"
                       f"{x_name}: %{{x:.1f}} {x_unit}<br>{y_label}: %{{y:.1f}}%<extra></extra>")))
    if highlight != "None":
        h = d[d["ticker"] == highlight]
        fig.add_trace(go.Scatter(
            x=h["px"], y=h["py"], mode="markers+text", name=highlight,
            text=h["fyear"].astype(str), textposition="top center", textfont=dict(color=INK_2, size=11),
            marker=dict(color=ORANGE, size=12, line=dict(color="white", width=1.5)),
            hovertemplate=f"<b>{highlight}</b> FY%{{text}}<br>{x_name}: %{{x:.1f}} {x_unit}<br>"
                          f"{y_label}: %{{y:.1f}}%<extra></extra>"))
    xs = np.linspace(d["px"].min(), d["px"].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=d["py"].mean() + slope * (xs - d["px"].mean()), mode="lines",
                             name="Regression line", line=dict(color=INK, width=2), hoverinfo="skip"))
    style_fig(fig, height=520, xaxis_title=f"{x_name} ({x_unit})", yaxis_title=f"{y_label} (%)",
              legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, theme=None)

    direction = "higher" if slope >= 0 else "lower"
    st.caption(f"Reading the line: across {len(d):,} firm-years, a 1 {x_unit} higher "
               f"{mid_sentence(x_name)} "
               f"goes with a {abs(slope):.2f} pp {direction} {return_label.lower()}, on average. "
               f"R² = {fit_r2:.3f}: this ratio alone explains {fit_r2:.1%} of the "
               f"variation in returns, {r2_meaning(fit_r2)}. Correlation is not causation."
               + (" With fixed effects, each point shows the firm-year's X and return relative to "
                  "the average of its " + " and ".join(w for w, on in [("fiscal year", year_fe),
                                                                         ("sector", sector_fe)] if on)
                  + ", plus the overall average so the axes keep their usual scale." if n_fe else ""))

    st.subheader(f"Average {return_label.lower()} by {x_name} decile")
    deciles = pd.qcut(d["px"].rank(method="first"), 10, labels=list(range(1, 11)))
    by_decile = d.groupby(deciles, observed=True).agg(avg_return=("py", "mean"),
                                                      median_x=("px", "median"),
                                                      firms=("py", "size"))
    fig2 = go.Figure(go.Bar(
        x=[f"D{i}" for i in by_decile.index], y=by_decile["avg_return"], marker=dict(color=BLUE),
        customdata=np.stack([by_decile["median_x"], by_decile["firms"]], axis=-1),
        hovertemplate=(f"%{{x}}<br>Median {x_name}: %{{customdata[0]:.1f}} {x_unit}<br>"
                       f"Average return: %{{y:.1f}}%<br>Firm-years: %{{customdata[1]}}<extra></extra>")))
    style_fig(fig2, height=360, xaxis_title=f"{x_name} decile (D1 = lowest 10%, D10 = highest 10%)",
              yaxis_title=f"Average {return_label.lower()} (%)", bargap=0.3)
    fig2.update_xaxes(showgrid=False)
    st.plotly_chart(fig2, theme=None)
    spread = by_decile["avg_return"].iloc[-1] - by_decile["avg_return"].iloc[0]
    st.caption(f"Firm-years are sorted into 10 equal groups by {x_name}. The top decile's "
               f"average return was {abs(spread):.1f} pp {'higher' if spread >= 0 else 'lower'} than "
               "the bottom decile's. Bars that rise from left to right mean firms with a higher X "
               "tended to have better stock years.")


# ---------------------------------------------------------------------------
# Tab 3: Ratio trends
# ---------------------------------------------------------------------------
with tabs[2]:
    trend_key = st.radio("Measure", ALL_KEYS, format_func=LABELS.get, horizontal=True)
    compare = st.selectbox("Compare one company (type its ticker)", ["None"] + tickers,
                           key="trend_company")
    label = "Stock return over the fiscal year" if trend_key == RETURN else LABELS[trend_key]

    # Levels of each ratio and the raw return for S&P 500 members in the selected years and sectors
    t = ratios[(ratios["sp500"] == 1) & ratios["fyear"].between(*years) & ratios["sector"].isin(sectors)]
    t = t.dropna(subset=[trend_key])
    if winsorize and len(t) >= 20:
        lo, hi = t[trend_key].quantile([0.01, 0.99])
        t = t.assign(**{trend_key: t[trend_key].clip(lo, hi)})
    g = t.groupby("fyear")[trend_key]
    q = pd.DataFrame({"25th percentile": g.quantile(0.25), "Median": g.median(),
                      "75th percentile": g.quantile(0.75), "Firms": g.size()})
    q.index.name = "Fiscal year"
    years_x = q.index.astype(int)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years_x, y=q["75th percentile"], mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=years_x, y=q["25th percentile"], mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(37,125,224,0.15)",
                             name="Middle 50% of S&P 500 firms", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=years_x, y=q["Median"], mode="lines+markers", name="S&P 500 median",
                             line=dict(color=BLUE, width=2), marker=dict(size=7),
                             hovertemplate=f"FY%{{x}}<br>Median {label}: %{{y:.1f}}%<extra></extra>"))
    if compare != "None":
        c = t[t["ticker"] == compare].sort_values("fyear")
        fig.add_trace(go.Scatter(x=c["fyear"], y=c[trend_key], mode="lines+markers", name=compare,
                                 line=dict(color=ORANGE, width=2), marker=dict(size=8),
                                 hovertemplate=f"{compare} FY%{{x}}<br>{label}: %{{y:.1f}}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    style_fig(fig, height=460, xaxis_title="Fiscal year", yaxis_title=f"{label} (%)",
              legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(dtick=1, showgrid=False)
    st.plotly_chart(fig, theme=None)
    st.caption("Ratio levels and raw stock returns (not market-adjusted) of the S&P 500 firms in the "
               "selected years and sectors, whatever the specification. The line is the median; the "
               "shaded band holds the middle 50% (25th to 75th percentile)."
               + (" Values are winsorized (sidebar setting)." if winsorize else ""))

    st.subheader(f"{label} by fiscal year")
    st.dataframe(q, column_config={c: st.column_config.NumberColumn(format="%.1f")
                                   for c in ["25th percentile", "Median", "75th percentile"]})


# ---------------------------------------------------------------------------
# Tab 4: Data
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Ratios, returns and their building blocks")
    st.caption("$ millions unless marked % or $ per share. S&P 500 firm-years for the selected years "
               "and sectors, before winsorizing, including rows missing a measure (those are left "
               "out of the analysis). Changes are in percentage points (pp).")
    search = st.text_input("Filter by ticker or company name")
    show = ratios[(ratios["sp500"] == 1) & ratios["fyear"].between(*years) & ratios["sector"].isin(sectors)]
    if search:
        show = show[show["ticker"].astype(str).str.contains(search, case=False, regex=False)
                    | show["company"].astype(str).str.contains(search, case=False, regex=False)]
    changes = {d: f"Change in {RATIOS[k]} (pp)" for k, d in CHANGES.items()}
    later = {RETURN: "Return FY t", "mkt_ret": "Market return FY t",
             RET_NEXT: "Return FY t+1", RET_SKIP: "Return FY t+2"}
    cols = {"ticker": "Ticker", "company": "Company", "sector": "Sector", "fyear": "FY",
            "fye_month": "FYE month", "sale": "Sales", "oiadp": "Op. profit (EBIT)", "ni": "Net income",
            "at": "Total assets", "equity": "Equity", "total_debt": "Total debt", "che": "Cash",
            "invested_capital": "Invested capital", "tax_rate": "Tax rate used", "nopat": "NOPAT",
            "prcc_f": "Price ($/share)", "ajex": "Split factor", **RATIOS, **changes, **later}
    table = show[list(cols)].rename(columns=cols).sort_values(["Ticker", "FY"])
    table["Tax rate used"] = 100 * table["Tax rate used"]
    money = ["Sales", "Op. profit (EBIT)", "Net income", "Total assets", "Equity", "Total debt",
             "Cash", "Invested capital", "NOPAT"]
    table[money] = table[money].round(0)
    cfg = {c: st.column_config.NumberColumn(format="localized") for c in money}
    cfg |= {c: st.column_config.NumberColumn(format="%.1f%%")
            for c in list(RATIOS.values()) + list(later.values()) + ["Tax rate used"]}
    cfg |= {c: st.column_config.NumberColumn(format="%+.1f") for c in changes.values()}
    cfg["FY"] = st.column_config.NumberColumn(format="%d")
    cfg["Price ($/share)"] = st.column_config.NumberColumn(format="%.2f")
    st.caption(f"{len(table):,} rows")
    st.dataframe(table, hide_index=True, column_config=cfg, height=480)
    st.download_button("Download this table (CSV)", table.to_csv(index=False).encode(),
                       file_name="sp500_ratios.csv", mime="text/csv")
    with st.expander("Raw WRDS file (first 1,000 rows)"):
        st.dataframe(funda.head(1000), hide_index=True)

    st.divider()
    st.subheader("Data check: S&P 500 firm-years per fiscal year")
    explain_n = frame_for(SPEC_EXPLAIN, (year_min, year_max)).groupby("fyear").size()
    predict_n = frame_for(SPEC_PREDICT, (year_min, year_max)).groupby("fyear").size()
    check = coverage.copy()
    check["Share of typical year"] = 100 * check["Share of typical year"]
    check["With all five ratios"] = members.groupby("fyear").size()
    check["In explanatory test"] = explain_n
    check["In predictive test"] = predict_n
    counts = ["With all five ratios", "In explanatory test", "In predictive test"]
    check[counts] = check[counts].fillna(0).astype(int)
    fig = go.Figure(go.Bar(
        x=check.index.astype(int), y=check["S&P 500 firm-years"],
        marker=dict(color=[BLUE if ok else AXIS for ok in check["Complete"]]),
        hovertemplate="FY%{x}<br>S&P 500 firm-years: %{y}<extra></extra>"))
    style_fig(fig, height=300, xaxis_title="Compustat fiscal year",
              yaxis_title="S&P 500 firm-years", bargap=0.25)
    fig.update_xaxes(dtick=1, showgrid=False)
    st.plotly_chart(fig, theme=None)
    newest = int(check.index.max())
    st.caption(
        f"Gray bars are incomplete years. Compustat's fiscal year t covers fiscal years ending from "
        f"June of t to May of t+1, so FY{newest} includes years ending as late as May {newest + 1}, and "
        "a company only appears after it files its 10-K. A year counts as complete when the file "
        "reaches May of t+1 and the year has at least 90% of the usual number of S&P 500 companies. "
        f"FY{last_complete} is the last complete year; later years are left out of the analysis.")
    st.dataframe(check, column_config={
        "Share of typical year": st.column_config.NumberColumn(
            format="%.0f%%", help="Firm-years as a share of the median year"),
        **{c: st.column_config.NumberColumn(format="%d") for c in
           ["S&P 500 firm-years", "With all five ratios", "In explanatory test", "In predictive test"]}})


# ---------------------------------------------------------------------------
# Tab 5: Concepts & help
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Key concepts")
    st.markdown("""
**The question.** Do more profitable companies have better stock years? The app asks it in two ways
for every S&P 500 company and fiscal year, and uses regression to measure how much of the variation
in stock returns the five profitability ratios explain.
""")

    st.subheader("Two specifications")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Explanatory (changes)**")
        st.latex(r"\text{Return}_{i,t} = \alpha + \beta \times (\text{Ratio}_{i,t} - \text{Ratio}_{i,t-1}) + \varepsilon_{i,t}")
        st.markdown("""
- **X** is the change in each ratio from fiscal year t-1 to t, in **percentage points**, not percent
  growth: ROA going from 8% to 10% is **+2 pp**, not +25%.
- **Y** is the stock return over the same fiscal year t.
- Changes are computed within the same company and only between consecutive fiscal years.
- Last year's ratio comes from the full data file, not only from the years picked in the slider,
  so the first selected year keeps its change (only the data file's own first year has none).
- It asks: **when profitability improves, does the stock go up in the same year?** Prices react
  to news, so this is where we expect the stronger link.
""")
    with c2:
        st.markdown("**Predictive (next-year returns)**")
        st.latex(r"\text{Return}_{i,t+2} = \alpha + \beta \times \text{Ratio}_{i,t} + \varepsilon_{i,t+2}")
        st.markdown("""
- **X** is the ratio level at fiscal year-end t, which investors can see once the annual report is out.
- **Y** is the stock return over a later fiscal year, so the test could have been run in real time.
- Firm-years whose return window isn't complete yet are dropped.
- It asks: **can investors earn higher returns by buying more profitable firms?** In an efficient
  market, public information is already in the price, so we expect a weak link.
""")

    st.subheader("The return window and look-ahead bias")
    st.markdown("""
Companies file their annual report (10-K) about 2 to 3 months after fiscal year-end, so a ratio for
December 2020 isn't public until around March 2021. Using a return that starts before that date uses
information investors didn't have yet: **look-ahead bias**. The ideal window is the 12 months
starting 4 months after year-end (FYE Dec 2020 → May 2021 to April 2022).

Our data file has share prices only at fiscal year-ends (Compustat annual), so a window can't start
4 months in. The app offers two windows instead:
- **Fiscal year t+2 (default, no look-ahead):** FYE Dec 2020 → return from Dec 2021 to Dec 2022. It
  starts 12 months after year-end, when every ratio is public, but 8 months later than the ideal
  window, so a signal that fades quickly can be missed.
- **Fiscal year t+1 (overlaps reporting):** FYE Dec 2020 → Dec 2020 to Dec 2021. The first 2 to 3
  months come before the 10-K, so it carries some look-ahead bias and gives an upper bound.

The exact 4-month offset needs monthly returns: compounding CRSP monthly returns (`msf.ret`, which
include dividends), linked to Compustat through the CCM link table. Our WRDS extract doesn't include
monthly returns, so the app builds annual returns from Compustat instead (see Stock returns below).
""")

    st.subheader("The five ratios")
    c1, c2 = st.columns(2)
    with c1:
        st.latex(r"ROIC = \frac{NOPAT}{\text{Invested capital}}")
        st.latex(r"NOPAT = \text{Operating profit} \times (1 - \text{tax rate})")
        st.latex(r"IC = \text{ST debt} + \text{LT debt} + \text{Shareholders' equity} - \text{Cash}")
        st.latex(r"\text{Net margin} = \frac{\text{Net income}}{\text{Sales}}")
        st.latex(r"\text{Operating margin} = \frac{EBIT}{\text{Sales}}")
        st.latex(r"ROA = \frac{\text{Net income}}{\text{Total assets}} \qquad "
                 r"ROE = \frac{\text{Net income}}{\text{Shareholders' equity}}")
        st.markdown("""
**Balances (sidebar):** ROIC, ROA and ROE always use the same convention: either the **average** of
the beginning and end of the year, (balance t + balance t-1) / 2, or the **year-end** balance.
Average balances match income earned over the whole year to the capital used over the whole year.
""")
    with c2:
        st.markdown("""
| Item | Compustat variable |
|---|---|
| Sales | `sale` |
| Operating profit / EBIT | `oiadp` |
| Net income | `ni` |
| Tax rate (effective) | `txt` / `pi` |
| Total assets | `at` |
| Cash | `che` |
| ST debt / LT debt | `dlc` / `dltt` |
| Shareholders' equity | `seq` (`ceq` if missing) |
| Share price, split factor, dividends | `prcc_f`, `ajex`, `dvpsx_f` |
| Fiscal year-end month | `fyr` |
""")

    st.subheader("Stock returns")
    st.latex(r"R_t = \frac{P_t / A_t + D_t / A_t}{P_{t-1} / A_{t-1}} - 1")
    st.markdown("""
- **P** is the share price at fiscal year-end, **D** is dividends per share and **A** is Compustat's
  split adjustment factor. Dividing by A keeps a stock split from looking like a price crash.
- Each return covers one company's own fiscal year. Returns for fiscal years t+1 and t+2 are the same
  company's next returns, used only when the fiscal years are consecutive.
- This annual total return is close to what compounding CRSP monthly returns would give. The main
  difference is that dividends are added at year-end instead of being reinvested during the year.
""")

    st.subheader("Market and year effects")
    st.markdown("""
In a year like 2008 almost every stock falls, and in 2009 almost every stock rises. Without an
adjustment, those market-wide swings swamp the differences between companies.
- **Market-adjusted return (default):** the stock's return minus the average return of all S&P 500
  stocks over the same 12 months (same fiscal year and same year-end month; if fewer than 20 firms
  share that year-end month, all S&P 500 stocks with that fiscal year are used). It asks: did the
  stock **beat the market**?
- **Year fixed effects:** the raw return, with a separate intercept for each fiscal year in the
  regression. Firms are then compared only with other firms in the same year. The result is
  usually close to the market-adjusted one.
- **Raw return:** no adjustment, useful to see how much the market's swings matter.
""")

    st.subheader("Sector effects")
    st.markdown("""
Margins and returns on capital differ a lot across industries for structural reasons: a 3% net margin
is normal for a grocer and weak for a software company. Pooling all sectors partly measures
**which sector** a firm is in rather than how profitable it is.
- **Sector fixed effects (default):** a separate intercept for each GICS sector, so firms are compared
  only with firms in the same sector.
- **Z-score within sector and year:** each ratio (or change in the explanatory test) is restated as
  the number of standard deviations above or below the average of its sector in that year:
  z = (ratio - sector-year average) / sector-year standard deviation. The slope is then the return
  for being 1 standard deviation more profitable than sector peers. Sector-years with fewer than 5
  firms are dropped.
- **None:** compares all firms with each other.
""")

    st.subheader("Regression and R²")
    st.latex(r"\text{Return}_{i,t} = \alpha + \beta \times \text{Ratio}_{i,t} + "
             r"\text{year}_t + \text{sector}_s + \varepsilon_{i,t}")
    st.markdown("""
- **Slope (β):** how many percentage points the return changes, on average, for a 1 unit higher X:
  1 pp for changes and levels, 1 standard deviation for z-scores.
- **R² (0 to 1):** the share of the variation in returns that the ratios explain. R² = 0.04 means 4%
  of the differences in returns line up with the ratios and 96% come from other things.
- **With fixed effects, R² is the within R²:** the share the ratios explain **beyond** the year and
  sector averages. The fixed effects alone can explain a lot (whole years go up or down), and that
  shouldn't be credited to the ratios. The app also reports the total R² including them.
- **Regression explorer with fixed effects:** each point shows the firm-year's X and return relative
  to its year and sector averages (plus the overall average, to keep the usual scale). The line
  through those points has exactly the regression slope.
- **Adjusted R²:** R² lowered for the number of variables, so adding variables can't raise it by luck.
- **p-value:** the chance of a relationship this strong if the true slope were zero. With five ratios
  tested, there's about a 40% chance that at least one looks significant at 10% by luck alone, the
  data-mining problem from Lecture 18.
- **Joint test:** tests whether all five slopes are zero at the same time.
""")

    st.subheader("Clustered standard errors")
    st.markdown("""
Ordinary standard errors assume every firm-year is a separate, independent piece of evidence. In a
panel of companies over years that isn't true:
- **The same firm appears in many years.** Its profitability and its returns are related from year
  to year, so 10 years of one firm are worth less than 10 different firms.
- **All firms in a year share the same news** (interest rates, recessions, market moods), so their
  returns move together.

Ignoring this makes standard errors too small and results look more significant than they are.
**Clustering by firm and by year** (two-way clustering, Cameron, Gelbach and Miller 2011; Petersen
2009) lets the errors be related within each firm and within each year. The app adds the firm part
and the year part and subtracts the overlap. With only about 10 years there are few year clusters,
so the t-test uses (number of years - 1) degrees of freedom, which is cautious.
""")

    st.subheader("Fama-MacBeth regressions")
    st.markdown("""
A second way to handle firms that move together within a year (Fama and MacBeth 1973):
1. Run the regression **separately for each fiscal year** (one cross-section per year).
2. Take the **average of the yearly slopes**.
3. The t-stat is that average divided by its standard error: the standard deviation of the yearly
   slopes / √(number of years).
4. The **average R²** is the typical share of returns the ratios explain within a single year.

It asks: **is the slope reliably the same sign year after year?** One great year can't carry the
result. A ratio that is significant in both the pooled (clustered) and the Fama-MacBeth results is a
sturdier finding. Market adjustment and year fixed effects don't change Fama-MacBeth slopes, because
each year already has its own intercept.
""")

    st.subheader("Multicollinearity: standardized coefficients and VIFs")
    st.markdown("""
Net margin, operating margin, ROA, ROIC and ROE all measure profitability, so they move closely
together. In the multiple regression this makes each coefficient unstable: it can flip sign or lose
significance even when the group as a whole explains returns.
- **VIF (variance inflation factor)** = 1 / (1 - R²), where R² comes from regressing one ratio on
  the other four. VIF = 1 means unrelated to the others; VIF = 10 means 90% of that ratio is explained
  by the others and its standard error is about √10 ≈ 3 times larger. Above 5 to 10 is high.
- **Standardized coefficient** = slope × (standard deviation of X / standard deviation of the
  return). It is the change in return, in standard deviations, for a one standard deviation change
  in the ratio, holding the others fixed. It puts ratios with different spreads on the same scale.
- With high VIFs, judge the ratios jointly (R², joint test) or one at a time (the single-ratio table).
""")

    st.subheader("Why the link may be weak")
    st.markdown("""
- In an efficient market, prices already reflect the profitability investors expect, so returns
  respond to **surprises**, not to the level of profitability (Lectures 15 to 17). That is why the
  explanatory test (changes, same year) usually beats the predictive test (levels, later years).
- Highly profitable firms often already trade at high multiples. Price-to-book equals ROE times P/E
  (Lecture 16), so a high ROE is usually priced in.
- A few percent of R² is still meaningful for annual returns. Finding a reliable signal is hard, and
  a pattern found in past data may not repeat (Lecture 18).
""")

    st.subheader("Data checks and caveats")
    st.markdown("""
- **Incomplete recent years:** Compustat's fiscal year t covers fiscal years ending from June of t to
  May of t+1, so FY2026 includes years ending as late as May 2027, and a company appears only after
  it files. The Data tab counts S&P 500 firm-years per fiscal year and flags incomplete years, which
  are left out of the analysis.
- **Robustness:** the Stock returns tab reruns both tests on every available year, which includes the
  2008 financial crisis, and once more without the 2008-09 returns.
- **S&P 500 membership:** a firm-year is included only if the company was in the S&P 500 at its
  fiscal year-end. Using past members, not only today's, avoids survivorship bias.
- **Financials and real estate** are excluded by default. Debt is part of their business, so invested
  capital and operating margin mean something different for them.
- **Winsorizing** caps each measure at its 1st and 99th percentiles, so a handful of extreme values
  (for example, ROE of a firm with tiny equity) can't drive the results.
- **Cash** is `che` and doesn't include long-term investments. **Debt** is `dlc + dltt` and doesn't
  include operating leases.
- **Effective tax rates** can be distorted by one-time items. The rate is capped at 0-50%, and the
  statutory rate is used when pretax income is negative.
- Ratios with a zero or negative denominator are left blank and the firm-year is dropped.
""")

    st.header("How to use the app")
    st.markdown("""
1. **Sidebar, Specification:** pick the explanatory test (changes vs same-year returns) or the
   predictive test (levels vs later returns), and for the predictive test, the return window.
2. **Sidebar, Ratio settings:** effective or statutory tax rate, and average or year-end balances.
3. **Sidebar, Sample:** choose fiscal years and sectors. The default is the last 10 complete years
   without financials and real estate.
4. **Sidebar, Analysis settings:** market-adjusted returns, year fixed effects or raw returns; sector
   fixed effects, z-scores or no sector adjustment; Pearson or Spearman; winsorizing.
5. **Stock returns tab:** start with the two specifications side by side, then the correlation bars,
   key findings and the multiple regression (pooled with clustered standard errors, next to
   Fama-MacBeth). The yearly heatmap and the robustness table show whether the link is stable.
6. **Regression explorer:** pick one ratio to see the scatter plot, regression line and average
   return by decile. Type a ticker to highlight one company.
7. **Ratio trends:** the S&P 500 median of each ratio and of the stock return over time.
8. **Data:** every number used, with a search box, a CSV download and the firm-years per year check.

**Hints**
- Compare the two specifications: a much higher R² for changes than for levels is what we expect if
  prices react to profitability news and quickly reflect public information.
- Switch the predictive window to t+1. If the link gets much stronger, part of it comes from the
  months before the annual report was public (look-ahead bias).
- Switch to raw returns and no sector adjustment to see how much market swings and sector
  differences matter.
- If a ratio is significant in the pooled regression but not in Fama-MacBeth, a few years drive it.
- If a result changes a lot between Pearson and Spearman, or with winsorizing off, a few extreme
  firm-years are driving it.
- A clear pattern across deciles can still come with a low R², because individual stocks vary a lot
  around the averages.
""")


# ---------------------------------------------------------------------------
# Tab 6: Sources & AI
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Sources")
    st.markdown(f"""
**Data** (Wharton Research Data Services, downloaded in {DATA_DOWNLOADED} with `wrds_sp500_extract.py`)
- Compustat North America, Fundamentals Annual (S&P Global Market Intelligence): `sale`, `oiadp`, `pi`,
  `txt`, `ni`, `at`, `che`, `dlc`, `dltt`, `seq`, `ceq`, `prcc_f`, `ajex`, `dvpsx_f`, `fyr`. Standard
  screens: consolidated (C), industrial format (INDL), standardized (STD), domestic population (D).
  The ratios **and the annual stock returns** come from this file.
- Compustat company header: GICS sector (`gsector`).
- CRSP S&P 500 constituents: which stocks were in the S&P 500, and when.
- CRSP/Compustat Merged (CCM) link table: matches CRSP's PERMNO to Compustat's GVKEY, used here
  only to mark S&P 500 membership. CRSP monthly returns are not used (see Concepts & help).
- Loaded file: {funda['gvkey'].nunique():,} companies, FY{funda['fyear'].min()} to FY{funda['fyear'].max()}.

**Course materials**
- AC420 Intro to Financial Analytics, Boston University, Prof. Peter Wysocki. Lectures 15 and 16
  (fundamental analysis, valuation and market multiples), 17 and 18 (measuring investment performance,
  market reactions to earnings, backtesting and data-mining cautions).
- Assignment #5 (Streamlit Sharpe ratio app) for the GitHub and Streamlit Community Cloud workflow,
  and the course example app (ac420example.streamlit.app) for the source-code tab.

**Methods**
- Fama, E. F., and J. D. MacBeth (1973). Risk, return, and equilibrium: Empirical tests.
  *Journal of Political Economy* 81(3), 607-636.
- Petersen, M. A. (2009). Estimating standard errors in finance panel data sets: Comparing
  approaches. *Review of Financial Studies* 22(1), 435-480.
- Cameron, A. C., J. B. Gelbach and D. L. Miller (2011). Robust inference with multiway clustering.
  *Journal of Business & Economic Statistics* 29(2), 238-249.

**Concepts**
- Ratio definitions as specified in the project proposal.
- ROIC and DuPont concepts as covered in standard valuation texts, such as Koller, Goedhart and
  Wessels, *Valuation: Measuring and Managing the Value of Companies* (McKinsey & Company).

**Software**
- Python, Streamlit, pandas, NumPy (regressions, clustered standard errors, Fama-MacBeth), SciPy
  (correlations and test distributions), Plotly (charts) and the `wrds` Python package (data download).

**Code repository**: [{GITHUB_URL}]({GITHUB_URL})
""")
    st.header("Use of AI")
    st.markdown("""
- **Claude (Anthropic)** was used to plan the app and to write a step-by-step build guide,
  including the Python code and the explanatory text in the Concepts tab.
- We then used Claude to add the explanatory and predictive specifications, market and sector
  adjustments, clustered standard errors, Fama-MacBeth regressions, VIFs and the data checks.
- We downloaded the data from WRDS, built and deployed the app by following the guide, checked the
  calculations against company annual reports and reviewed every change.
""")
    st.caption("For educational purposes only. Not investment advice.")


# ---------------------------------------------------------------------------
# Tab 7: Source code
# ---------------------------------------------------------------------------
with tabs[6]:
    st.header("Source code")
    st.markdown(f"GitHub repository: [{GITHUB_URL}]({GITHUB_URL})")
    st.subheader("Streamlit app: app.py")
    st.code(Path(__file__).read_text(encoding="utf-8"), language="python", line_numbers=True)
    extract = APP_DIR / "wrds_sp500_extract.py"
    if extract.exists():
        st.subheader("WRDS data download (run on WRDS JupyterHub): wrds_sp500_extract.py")
        st.code(extract.read_text(encoding="utf-8"), language="python", line_numbers=True)
    st.subheader("requirements.txt")
    st.code((APP_DIR / "requirements.txt").read_text(encoding="utf-8"), language="text")
