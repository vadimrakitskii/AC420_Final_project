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
NEEDED_COLS = ["fyear", "sale", "oiadp", "pi", "txt", "ni", "at", "che", "dlc", "dltt", "seq",
               "prcc_f", "ajex"]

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
    "stock_return": "Stock return",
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
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]

    # No fyear column? Build it from datadate with Compustat's rule:
    # a fiscal year ending January to May belongs to the prior calendar year.
    if "fyear" not in df.columns and "datadate" in df.columns:
        text = df["datadate"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        dates = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
        for fmt in ["%Y%m%d", "%Y-%m-%d", "%m/%d/%Y", "%d%b%Y", "%Y/%m/%d"]:
            dates = dates.fillna(pd.to_datetime(text, format=fmt, errors="coerce"))
        df["fyear"] = dates.dt.year - (dates.dt.month <= 5).astype(int)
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

    # Annual stock return for the fiscal year: split-adjusted, dividends included
    split_factor = df["ajex"].where(df["ajex"] > 0)
    df["adj_price"] = df["prcc_f"] / split_factor
    dividends = df["dvpsx_f"].fillna(0) if "dvpsx_f" in df.columns else 0
    prior_price = df.groupby("ticker")["adj_price"].shift(1).where(consecutive)
    df["stock_return"] = 100 * ((df["adj_price"] + dividends / split_factor) / prior_price - 1)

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
st.caption("Correlations between ROIC, net margin, operating margin, ROA, ROE and stock returns "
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


# ---------------------------------------------------------------------------
# Tab 1: Correlations
# ---------------------------------------------------------------------------
with tabs[0]:
    view = st.radio(
        "Which comparison?",
        ["Pooled (all firm-years)", "Within-company (de-meaned)", "One company", "One fiscal year"],
        horizontal=True,
        help="Pooled mixes differences between companies with changes over time. "
             "Within-company removes each firm's average level, so only year-to-year swings count.")

    data = sample
    note = ""
    if view == "Within-company (de-meaned)":
        data = demean(sample)
        note = "Each ratio is measured as the gap from that company's own average over the selected years."
    elif view == "One company":
        t = st.selectbox("Company", tickers, format_func=lambda t: f"{t} - {COMPANIES[t][0]}")
        data = sample[sample["ticker"] == t]
        note = f"Time series for {COMPANIES[t][0]} only."
    elif view == "One fiscal year":
        yrs = sorted(sample["fyear"].unique(), reverse=True)
        y = st.selectbox("Fiscal year", yrs)
        data = sample[sample["fyear"] == y]
        note = f"Cross-section of the selected companies in FY{y}."

    n = len(data)
    if n < 3:
        st.info("This view has fewer than 3 observations. Pick a different company, year or range.")
    else:
        if n < 10:
            st.warning(f"Only {n} observations. Correlations this small are very noisy; "
                       "treat them as descriptive, not conclusive.")
        r, p = corr_matrix(data, method)
        labels = [RATIOS[k] for k in RATIO_KEYS]
        r_disp = pd.DataFrame(r.values, index=labels, columns=labels)
        text = [["" if i == j else f"{r.values[i, j]:.2f}{stars(p.values[i, j])}"
                 for j in range(len(labels))] for i in range(len(labels))]
        for i in range(len(labels)):
            text[i][i] = "1"

        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader(f"{method} correlation matrix")
            st.caption(f"{note} n = {n} firm-years. Stars: * p<0.10, ** p<0.05, *** p<0.01.".strip())
            st.plotly_chart(heatmap(r_disp, text), theme=None)
        pt = pair_table(data, method)
        with right:
            st.subheader("Key findings")
            top, low = pt.iloc[0], pt.iloc[-1]
            sig = int(pt["Significant at 5%"].sum())
            st.markdown(
                f"- **Strongest link:** {top['Pair']} (r = {top['r']:.2f}, {top['Strength'].lower()}).\n"
                f"- **Weakest link:** {low['Pair']} (r = {low['r']:.2f}).\n"
                f"- **{sig} of {len(pt)}** pairs are significant at the 5% level.\n"
                f"- Average |r| across all pairs: **{pt['r'].abs().mean():.2f}**.")
            st.caption("Correlations near 1 are partly mechanical: the ratios share numerators "
                       "(see Concepts & help). The interesting pairs are the weaker ones.")
        st.subheader(f"All {len(pt)} pairs, strongest first")
        st.dataframe(pt, hide_index=True, column_config={
            "r": st.column_config.NumberColumn(format="%.2f"),
            "p-value": st.column_config.NumberColumn(format="%.4f"),
            "Significant at 5%": st.column_config.CheckboxColumn()})

    st.divider()
    st.subheader("Is the relationship the same for every company?")
    st.caption("Each column is one company's own time-series correlation over the selected years "
               "(needs at least 4 years). The last column is the pooled panel. "
               "A pair that is blue for every company is a robust relationship.")
    c_tab, n_tab = consistency_table(sample, method)
    if c_tab.drop(columns="All (pooled)").notna().any().any():
        text = [["" if pd.isna(v) else f"{v:.2f}" for v in row] for row in c_tab.values]
        hover = [[f"n = {n_tab[c]}" for c in c_tab.columns] for _ in c_tab.index]
        st.plotly_chart(heatmap(c_tab, text, hover_extra=hover, height=520), theme=None)
        avg_within = c_tab.drop(columns="All (pooled)").mean(axis=1)
        gap = (c_tab["All (pooled)"] - avg_within).abs().sort_values(ascending=False)
        if not gap.dropna().empty:
            name = gap.index[0]
            st.caption(f"Biggest gap between pooled and typical within-company correlation: "
                       f"**{name}** (pooled {c_tab.loc[name, 'All (pooled)']:.2f} vs average "
                       f"within-company {avg_within[name]:.2f}). A big gap means the pooled number "
                       f"is driven by differences between companies, not by how each company's "
                       f"ratios move over time.")
    else:
        st.info("Select at least 4 fiscal years to compare companies.")


# ---------------------------------------------------------------------------
# Tab 2: Pair explorer
# ---------------------------------------------------------------------------
with tabs[1]:
    c1, c2, c3 = st.columns([1, 1, 1])
    x_key = c1.selectbox("X axis", RATIO_KEYS, index=1, format_func=RATIOS.get)
    y_key = c2.selectbox("Y axis", RATIO_KEYS, index=0, format_func=RATIOS.get)
    highlight = c3.selectbox("Highlight a company", ["None"] + tickers,
                             format_func=lambda t: t if t == "None" else f"{t} - {COMPANIES[t][0]}")
    o1, o2 = st.columns(2)
    within = o1.toggle("Within-company (de-meaned)",
                       help="Plot each ratio as the gap from the company's own average.")
    per_firm = o2.toggle("Add a fit line for each company")

    d = demean(sample) if within else sample
    if x_key == y_key:
        st.info("Pick two different ratios.")
    else:
        fig = go.Figure()
        order = [t for t in COMPANIES if t in tickers and t != highlight]
        if highlight != "None":
            order.append(highlight)  # draw the highlighted company on top
        for t in order:
            dt = d[d["ticker"] == t]
            if dt.empty:
                continue
            name, color, symbol = COMPANIES[t]
            faded = highlight != "None" and t != highlight
            fig.add_trace(go.Scatter(
                x=dt[x_key], y=dt[y_key], mode="markers", name=t,
                marker=dict(color=MUTED if faded else color, symbol=symbol, size=11,
                            line=dict(color="white", width=1.5)),
                customdata=np.stack([dt["company"], dt["fyear"]], axis=-1),
                hovertemplate=(f"<b>%{{customdata[0]}}</b> FY%{{customdata[1]}}<br>"
                               f"{RATIOS[x_key]}: %{{x:.1f}}<br>{RATIOS[y_key]}: %{{y:.1f}}"
                               "<extra></extra>")))
            if per_firm and len(dt) >= 3 and dt[x_key].nunique() > 1:
                fit = stats.linregress(dt[x_key], dt[y_key])
                xs = np.linspace(dt[x_key].min(), dt[x_key].max(), 20)
                fig.add_trace(go.Scatter(x=xs, y=fit.intercept + fit.slope * xs, mode="lines",
                                         line=dict(color=MUTED if faded else color, width=2),
                                         showlegend=False, hoverinfo="skip"))
        fit = stats.linregress(d[x_key], d[y_key])
        xs = np.linspace(d[x_key].min(), d[x_key].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=fit.intercept + fit.slope * xs, mode="lines",
                                 name="Pooled fit", line=dict(color=INK, width=2),
                                 hoverinfo="skip"))
        style_fig(fig, height=520, xaxis_title=ratio_label(x_key, within),
                  yaxis_title=ratio_label(y_key, within),
                  legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK_2)))

        rho = corr_test(d[x_key], d[y_key], "Spearman")[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Pearson r", f"{fit.rvalue:.2f}")
        m2.metric("Spearman rho", f"{rho:.2f}")
        m3.metric("R-squared", f"{fit.rvalue ** 2:.2f}")
        m4.metric("Slope", f"{fit.slope:.2f}")
        m5.metric("p-value", "<0.001" if fit.pvalue < 0.001 else f"{fit.pvalue:.3f}")
        st.plotly_chart(fig, theme=None)
        direction = "higher" if fit.slope >= 0 else "lower"
        if within:
            reading = (f"when a company's {in_sentence(x_key)} is 1 pp above its own average, its "
                       f"{in_sentence(y_key)} is {abs(fit.slope):.2f} pp {direction} than its own "
                       f"average, on average")
        else:
            reading = (f"across {len(d)} firm-years, a 1 pp higher {in_sentence(x_key)} goes with a "
                       f"{abs(fit.slope):.2f} pp {direction} {in_sentence(y_key)}, on average")
        st.caption(f"Reading the line: {reading}. {RATIOS[x_key]} explains "
                   f"{fit.rvalue ** 2:.0%} of the variation in {in_sentence(y_key)}. "
                   "Correlation is not causation.")


# ---------------------------------------------------------------------------
# Tab 3: Ratio trends
# ---------------------------------------------------------------------------
with tabs[2]:
    trend_key = st.radio("Ratio", RATIO_KEYS, format_func=RATIOS.get, horizontal=True)
    d = sample
    fig = go.Figure()
    ends = []  # (ticker, last fiscal year, last value) for direct labels
    for t in [t for t in COMPANIES if t in tickers]:
        dt = d[d["ticker"] == t].sort_values("fyear")
        if dt.empty:
            continue
        name, color, symbol = COMPANIES[t]
        fig.add_trace(go.Scatter(
            x=dt["fyear"], y=dt[trend_key], mode="lines+markers", name=t,
            line=dict(color=color, width=2), marker=dict(color=color, symbol=symbol, size=8),
            hovertemplate=f"<b>{name}</b> FY%{{x}}<br>{RATIOS[trend_key]}: %{{y:.1f}}%<extra></extra>"))
        ends.append((t, dt["fyear"].iloc[-1], dt[trend_key].iloc[-1]))
    if ends:
        span = d[trend_key].max() - d[trend_key].min()
        label_y = spread_labels([e[2] for e in ends], min_gap=0.05 * span if span > 0 else 1)
        x_end = max(e[1] for e in ends)
        for (t, x_last, _), y_lab in zip(ends, label_y):
            fig.add_annotation(x=x_end, y=y_lab, text=t, showarrow=False, xanchor="left",
                               xshift=10, font=dict(color=INK_2, size=12))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    style_fig(fig, height=480, xaxis_title="Fiscal year", yaxis_title=f"{RATIOS[trend_key]} (%)",
              hovermode="closest", legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(dtick=1, showgrid=False)
    st.plotly_chart(fig, theme=None)
    if winsorize:
        st.caption("Values are winsorized (sidebar setting).")

    a, b = st.columns(2)
    with a:
        st.subheader(f"{RATIOS[trend_key]} by company")
        summ = (d.groupby("ticker")[trend_key]
                  .agg(["mean", "median", "std", "min", "max", "count"])
                  .reindex([t for t in COMPANIES if t in tickers]).dropna(how="all"))
        summ.index.name = "Ticker"
        summ.columns = ["Mean", "Median", "Std dev", "Min", "Max", "Years"]
        st.dataframe(summ, column_config={c: st.column_config.NumberColumn(format="%.1f")
                                          for c in ["Mean", "Median", "Std dev", "Min", "Max"]})
    with b:
        st.subheader("Latest fiscal year in range")
        latest = d.sort_values("fyear").groupby("ticker").tail(1)
        latest = latest.set_index("ticker").reindex([t for t in COMPANIES if t in latest["ticker"].values])
        snap = latest[["fyear"] + RATIO_KEYS].rename(columns={"fyear": "FY", **RATIOS})
        snap.index.name = "Ticker"
        st.dataframe(snap, column_config={RATIOS[k]: st.column_config.NumberColumn(format="%.1f%%")
                                          for k in RATIO_KEYS} | {"FY": st.column_config.NumberColumn(format="%d")})


# ---------------------------------------------------------------------------
# Tab 4: Data
# ---------------------------------------------------------------------------
with tabs[3]:
    st.subheader("Ratios and their building blocks")
    st.caption("$ millions unless marked %. All firm-years for the selected companies and years, "
               "including any that are missing a ratio (those are left out of the correlations).")
    show = ratios[ratios["ticker"].isin(tickers) & ratios["fyear"].between(*years)]
    cols = {"ticker": "Ticker", "fyear": "FY", "sale": "Sales", "oiadp": "Op. profit (EBIT)",
            "pi": "Pretax income", "txt": "Income taxes", "tax_rate": "Tax rate used",
            "nopat": "NOPAT", "ni": "Net income", "at": "Total assets", "equity": "Equity",
            "total_debt": "Total debt", "che": "Cash", "invested_capital": "Invested capital",
            "avg_ic": "Avg invested capital", **RATIOS}
    table = show[list(cols)].rename(columns=cols).sort_values(["Ticker", "FY"])
    table["Tax rate used"] = 100 * table["Tax rate used"]
    money = ["Sales", "Op. profit (EBIT)", "Pretax income", "Income taxes", "NOPAT", "Net income",
             "Total assets", "Equity", "Total debt", "Cash", "Invested capital",
             "Avg invested capital"]
    table[money] = table[money].round(0)
    cfg = {c: st.column_config.NumberColumn(format="localized") for c in money}
    cfg |= {c: st.column_config.NumberColumn(format="%.1f%%")
            for c in list(RATIOS.values()) + ["Tax rate used"]}
    cfg["FY"] = st.column_config.NumberColumn(format="%d")
    st.dataframe(table, hide_index=True, column_config=cfg, height=480)
    st.download_button("Download this table (CSV)", table.to_csv(index=False).encode(),
                       file_name="mag7_ratios.csv", mime="text/csv")
    with st.expander("Raw Compustat extract"):
        st.dataframe(funda, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 5: Concepts & help
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Key concepts")
    st.markdown("""
**The question.** Profitability can be measured many ways. If ROIC, margins, ROA and ROE all
rank companies the same way, an analyst could track just one of them. If they diverge, each ratio
tells you something different. This app measures how closely the five ratios move together for
the Magnificent 7.
""")

    st.subheader("The five ratios")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Return on invested capital (ROIC)**: after-tax operating profit per dollar "
                    "of capital supplied by lenders and shareholders.")
        st.latex(r"ROIC = \frac{NOPAT}{\tfrac{1}{2}(IC_t + IC_{t-1})}")
        st.latex(r"NOPAT = \text{Operating profit} \times (1 - \text{tax rate})")
        st.latex(r"IC = \text{ST debt} + \text{LT debt} + \text{Shareholders' equity} - \text{Cash}")
        st.markdown("**Net margin**: how much of each sales dollar is left as net income.")
        st.latex(r"\text{Net margin} = \frac{\text{Net income}}{\text{Sales}}")
        st.markdown("**Operating margin**: profit from operations before interest and taxes.")
        st.latex(r"\text{Operating margin} = \frac{EBIT}{\text{Sales}}")
    with c2:
        st.markdown("**Return on assets (ROA)**: net income per dollar of total assets.")
        st.latex(r"ROA = \frac{\text{Net income}}{\text{Total assets}}")
        st.markdown("**Return on equity (ROE)**: net income per dollar of shareholders' equity.")
        st.latex(r"ROE = \frac{\text{Net income}}{\text{Shareholders' equity}}")
        st.markdown("""
| Item | Compustat variable |
|---|---|
| Sales | `sale` |
| Operating profit / EBIT | `oiadp` (operating income after depreciation) |
| Net income | `ni` |
| Tax rate (effective) | `txt` / `pi` |
| Total assets | `at` |
| Cash | `che` (cash and short-term investments) |
| ST debt / LT debt | `dlc` / `dltt` |
| Shareholders' equity | `seq` (`ceq` if missing) |
| Share price, split factor, dividends | `prcc_f`, `ajex`, `dvpsx_f` |
""")

    st.subheader("Why these ratios should be correlated: the DuPont links")
    st.markdown("The ratios share numerators and denominators, so some correlation is built in. "
                "The DuPont identity shows where they can come apart:")
    st.latex(r"ROA = \underbrace{\frac{NI}{Sales}}_{\text{net margin}} \times "
             r"\underbrace{\frac{Sales}{Assets}}_{\text{asset turnover}} \qquad "
             r"ROE = ROA \times \underbrace{\frac{Assets}{Equity}}_{\text{leverage}}")
    st.latex(r"ROIC \approx \text{Operating margin} \times (1 - t) \times \frac{Sales}{IC}")
    st.markdown("""
- **Net margin vs operating margin** differ only by interest, other non-operating items and taxes.
  For cash-rich firms with little debt they should be very close.
- **Margins vs returns** differ by *turnover*. Amazon earns thin margins on a very large sales base;
  NVIDIA and Microsoft earn wide margins. Turnover differences weaken the pooled margin-return link.
- **ROA vs ROE** differ by *leverage*. Large share buybacks shrink equity, so a company like Apple can
  show ROE far above 100% without being proportionally more profitable. Watch for this in the data.
- **ROIC vs ROE**: ROIC adds back debt and subtracts cash, so firms with big cash piles and big
  buybacks can rank very differently on the two.
""")

    st.subheader("Stock returns")
    st.latex(r"R_t = \frac{P_t / A_t + D_t / A_t}{P_{t-1} / A_{t-1}} - 1")
    st.markdown("""
- **P** is the share price at fiscal year-end (`prcc_f`), **D** is dividends per share (`dvpsx_f`)
  and **A** is Compustat's split adjustment factor (`ajex`). Dividing by A puts every year on the
  same share basis, so a stock split (such as NVIDIA's 10-for-1 in 2024) doesn't look like a crash.
- The return covers the same fiscal year as the accounting ratios.
- Raw share prices are not compared across companies: a $400 share isn't "worth more" than a $40 one.
- Expect weaker links than among the accounting ratios. Prices move on news and changing
  expectations (Lectures 15 to 17), so a very profitable year the market already expected can
  come with a flat or falling stock.
""")

    st.subheader("How to read a correlation")
    st.markdown("""
- **r** runs from -1 (move in opposite directions) to +1 (move together). 0 means no straight-line relationship.
- **Pearson** uses the actual values; one extreme year can drive it. **Spearman** uses ranks and is
  more robust to outliers such as Tesla's early loss years or Apple's very high ROE.
- **p-value**: the chance of seeing a correlation this large if the true correlation were zero.
  With 15 pairs tested at once, one or two may look "significant" at 10% by luck alone. This is the
  data-mining problem from Lecture 18.
- **Pooled vs within-company**: pooled correlations mix *level differences between companies*
  (NVIDIA is always more profitable than Amazon) with *changes over time*. The within-company view
  removes each firm's average so only the time variation remains.
- Firm-years of the same company are not independent, so pooled p-values are optimistic.
""")

    st.subheader("Accounting caveats")
    st.markdown("""
- **Fiscal years differ**: Apple ends in September, Microsoft in June, NVIDIA in late January.
  Compustat assigns fiscal years ending January to May to the prior calendar year (NVIDIA's
  year ending January 2025 is FY2024).
- **Cash** is `che` (cash plus short-term investments). Long-term marketable securities
  (large at Apple and Alphabet) are not subtracted, so invested capital is on the high side for them.
- **Debt** is `dlc + dltt`; operating lease liabilities are not included.
- **Effective tax rates** can be distorted by one-time items (for example, a valuation-allowance
  release). The rate is capped at 0-50%, and the statutory rate is used when pretax income is negative.
  Switch to the statutory rate in the sidebar to check sensitivity.
- Ratios with a zero or negative denominator (such as negative average invested capital or equity)
  are left blank rather than shown as misleading numbers.
""")

    st.header("How to use the app")
    st.markdown("""
1. **Sidebar, Sample**: choose companies and the fiscal-year range. The default is the last 10 years.
2. **Sidebar, Ratio settings**: choose the tax rate for NOPAT and whether ROA and ROE use year-end
   or average balances.
3. **Correlations tab**: start with *Pooled*, then switch to *Within-company* to see whether the
   relationship survives once company-level differences are removed. The bottom heatmap shows each
   company separately.
4. **Pair explorer**: pick any two ratios. Highlight one company to see where it sits; add
   per-company fit lines to see whether slopes differ.
5. **Ratio trends**: see how each ratio evolved. Useful for spotting the outliers that drive correlations.
6. **Data**: every number used, with a CSV download.

**Hints**
- If a correlation changes a lot between Pearson and Spearman, it is being driven by a few extreme points.
- Try removing Tesla (early losses) or Apple (very high ROE) and see which correlations move.
- *One fiscal year* has at most 7 observations, so use it for description, not inference.
- Hover over any chart for exact values.
""")

# ---------------------------------------------------------------------------
# Tab 6: Sources & AI
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Sources")
    st.markdown(f"""
**Data**
- Compustat North America, Fundamentals Annual, S&P Global Market Intelligence. Downloaded from
  Wharton Research Data Services (WRDS) in {DATA_DOWNLOADED}. Screens: consolidated statements (C),
  industrial format (INDL), standardized data (STD), domestic population (D), U.S. dollars.
  Companies selected by Compustat gvkey. Variables: `sale`, `oiadp`, `pi`, `txt`, `ni`, `at`,
  `che`, `dlc`, `dltt`, `seq`, `ceq`, `prcc_f`, `ajex`, `dvpsx_f`.
  Loaded file: {len(funda)} firm-years, FY{funda['fyear'].min()} to FY{funda['fyear'].max()}.

**Course materials**
- AC420 Intro to Financial Analytics, Boston University, Prof. Peter Wysocki. Lectures 15 and 16
  (fundamental analysis, valuation and market multiples), 17 and 18 (measuring investment performance,
  backtesting and data-mining cautions).
- Assignment #5 (Streamlit Sharpe ratio app) for the GitHub and Streamlit Community Cloud workflow,
  and the course example app (ac420example.streamlit.app) for the source-code tab.

**Concepts**
- Ratio definitions as specified in the project proposal.
- DuPont decomposition of ROE and ROIC concepts as covered in standard financial statement
  analysis and valuation texts, such as Koller, Goedhart and Wessels, *Valuation: Measuring and
  Managing the Value of Companies* (McKinsey & Company).

**Software**
- Python, Streamlit, pandas, NumPy, SciPy (correlation tests and regressions) and Plotly (charts).

**Code repository**: [{GITHUB_URL}]({GITHUB_URL})
""")
    st.header("Use of AI")
    st.markdown("""
- **Claude (Anthropic)** was used to plan the app and to write a step-by-step build guide,
  including the Python code and the explanatory text in the Concepts tab.
- I downloaded the data from WRDS, built and deployed the app by following the guide, and checked
  the ratio calculations against the companies' annual reports.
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
    st.subheader("requirements.txt")
    st.code((APP_DIR / "requirements.txt").read_text(encoding="utf-8"), language="text")
