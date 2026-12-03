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


def corr_matrix(s: pd.DataFrame, method: str):
    k = len(RATIO_KEYS)
    r = pd.DataFrame(np.eye(k), index=RATIO_KEYS, columns=RATIO_KEYS)
    p = pd.DataFrame(np.zeros((k, k)), index=RATIO_KEYS, columns=RATIO_KEYS)
    for a, b in combinations(RATIO_KEYS, 2):
        rv, pv = corr_test(s[a], s[b], method)
        r.loc[a, b] = r.loc[b, a] = rv
        p.loc[a, b] = p.loc[b, a] = pv
    return r, p


def strength(r: float) -> str:
    if pd.isna(r):
        return "n/a"
    a = abs(r)
    label = ("Very strong" if a >= 0.8 else "Strong" if a >= 0.6 else
             "Moderate" if a >= 0.4 else "Weak" if a >= 0.2 else "Very weak")
    return f"{label} {'positive' if r > 0 else 'negative'}" if a >= 0.2 else label


def stars(p: float) -> str:
    if pd.isna(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def pair_table(s: pd.DataFrame, method: str) -> pd.DataFrame:
    rows = []
    for a, b in combinations(RATIO_KEYS, 2):
        r, p = corr_test(s[a], s[b], method)
        rows.append({"Pair": f"{RATIOS[a]} vs {RATIOS[b]}", "r": r, "p-value": p,
                     "Strength": strength(r), "Significant at 5%": bool(p < 0.05)})
    out = pd.DataFrame(rows)
    return out.reindex(out["r"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def consistency_table(s: pd.DataFrame, method: str, min_obs: int = 4):
    """Correlation of every ratio pair inside each company's own time series."""
    tickers = [t for t in COMPANIES if t in set(s["ticker"])]
    pairs = list(combinations(RATIO_KEYS, 2))
    idx = [f"{RATIOS[a]} vs {RATIOS[b]}" for a, b in pairs]
    r_tab = pd.DataFrame(index=idx, columns=tickers + ["All (pooled)"], dtype=float)
    n_tab = pd.Series({t: int((s["ticker"] == t).sum()) for t in tickers} | {"All (pooled)": len(s)})
    for (a, b), name in zip(pairs, idx):
        for t in tickers:
            d = s[s["ticker"] == t]
            r_tab.loc[name, t] = corr_test(d[a], d[b], method)[0] if len(d) >= min_obs else np.nan
        r_tab.loc[name, "All (pooled)"] = corr_test(s[a], s[b], method)[0]
    return r_tab, n_tab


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


def heatmap(z: pd.DataFrame, text, hover_extra=None, height=460) -> go.Figure:
    vals = z.values.astype(float)
    fig = go.Figure(go.Heatmap(
        z=vals, x=list(z.columns), y=list(z.index), zmin=-1, zmax=1, colorscale=CORR_SCALE,
        xgap=2, ygap=2, hoverongaps=False, customdata=hover_extra,
        hovertemplate=("%{y} / %{x}<br>r = %{z:.2f}" +
                       ("<br>%{customdata}" if hover_extra is not None else "") + "<extra></extra>"),
        colorbar=dict(title=dict(text="r"), tickvals=[-1, -0.5, 0, 0.5, 1], thickness=12)))
    # Dark text on light cells, white text on dark cells
    for i, row in enumerate(z.index):
        for j, col in enumerate(z.columns):
            v = vals[i, j]
            if np.isnan(v):
                continue
            fig.add_annotation(x=col, y=row, text=text[i][j], showarrow=False,
                               font=dict(color="white" if abs(v) >= 0.6 else INK, size=13))
    style_fig(fig, height=height)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return fig


def in_sentence(k: str) -> str:
    """Ratio name for use mid-sentence: 'net margin', but keep 'ROIC', 'ROA', 'ROE'."""
    name = RATIOS[k]
    return name if name.isupper() else name.lower()


def spread_labels(ys, min_gap):
    """Nudge end-of-line labels apart so they never overlap. Returns new y positions."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out


def ratio_label(k: str, within: bool = False) -> str:
    return f"{RATIOS[k]} (pp vs company avg)" if within else f"{RATIOS[k]} (%)"

# ---------------------------------------------------------------------------
# Page header, data and sidebar
# ---------------------------------------------------------------------------
st.title("Magnificent 7: How Do Profitability Ratios Move Together?")
st.caption("Correlations between ROIC, net margin, operating margin, ROA and ROE "
           "for Apple, Microsoft, Alphabet, Amazon, Meta, NVIDIA and Tesla. "
           "Data: Compustat Fundamentals Annual via WRDS.")

if not DATA_PATH.exists():
    st.error("Data file not found. Upload your WRDS download to the data folder of your "
             "GitHub repository and name it mag7_funda.csv (Step 2 of the guide).")
    st.stop()

try:
    funda = load_funda(str(DATA_PATH))
except Exception as exc:  # show a readable message instead of a crash
    st.error(f"Could not read data/mag7_funda.csv: {exc}")
    st.stop()

with st.sidebar:
    st.header("Ratio settings")
    tax_method = st.radio(
        "Tax rate in NOPAT", ["Effective", "Statutory"],
        help="Effective = income taxes / pretax income (capped at 0-50%; statutory rate used "
             "when pretax income is negative). Statutory = 35% before FY2018, 21% from FY2018.")
    balance_method = st.radio(
        "Balances for ROA and ROE", ["Year-end", "Average"],
        help="Year-end matches the project formulas. Average uses (beginning + end) / 2. "
             "ROIC always uses average invested capital.")

ratios = compute_ratios(funda, tax_method, balance_method)
complete = ratios.dropna(subset=RATIO_KEYS)
if complete.empty:
    st.error("The data file has no firm-years with all five ratios.")
    st.stop()

year_min, year_max = int(complete["fyear"].min()), int(complete["fyear"].max())
default_start = max(year_min, year_max - 9)

with st.sidebar:
    st.header("Sample")
    available = [t for t in COMPANIES if t in set(complete["ticker"])]
    tickers = st.multiselect("Companies", available, default=available,
                             format_func=lambda t: f"{t} - {COMPANIES[t][0]}")
    years = st.slider("Fiscal years", year_min, year_max, (default_start, year_max))
    method = st.radio("Correlation method", ["Pearson", "Spearman"],
                      help="Pearson measures straight-line co-movement. Spearman uses ranks, "
                           "so a few extreme years (such as early Tesla losses) matter less.")
    winsorize = st.checkbox("Winsorize ratios at 5th / 95th percentile",
                            help="Caps extreme values in the selected sample before computing "
                                 "correlations.")
    st.caption(f"Data: {len(funda)} firm-years, FY{funda['fyear'].min()} to "
               f"FY{funda['fyear'].max()}. Fiscal years follow Compustat's fyear.")

if not tickers:
    st.info("Pick at least one company in the sidebar.")
    st.stop()

sample = build_sample(ratios, tickers, years, winsorize)
if len(sample) < 3:
    st.info("Fewer than 3 firm-years match these filters. Widen the year range or add companies.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Firm-years in sample", f"{len(sample)}")
k2.metric("Fiscal years", f"{years[0]}-{years[1]}")
k3.metric("Median ROIC", f"{sample['roic'].median():.1f}%")
k4.metric("Median net margin", f"{sample['net_margin'].median():.1f}%")

tabs = st.tabs(["Correlations", "Pair explorer", "Ratio trends", "Data",
                "Concepts & help", "Sources & AI", "Source code"])
