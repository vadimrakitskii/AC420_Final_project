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
GITHUB_URL = "https://github.com/vadimrakitskii/ac420finalproject"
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
RETURN = "stock_return"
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

    assets = df["avg_assets"] if balance_method == "Average" else df["at"]
    equity_base = df["avg_equity"] if balance_method == "Average" else df["equity"]
    sales = df["sale"].where(df["sale"] > 0)

    # The five ratios. A zero or negative denominator gives a blank, not a number.
    df["roic"] = 100 * df["nopat"] / df["avg_ic"].where(df["avg_ic"] > 0)
    df["net_margin"] = 100 * df["ni"] / sales
    df["op_margin"] = 100 * df["oiadp"] / sales
    df["roa"] = 100 * df["ni"] / assets.where(assets > 0)
    df["roe"] = 100 * df["ni"] / equity_base.where(equity_base > 0)

    # Annual stock return for the fiscal year: split-adjusted, dividends included
    split_factor = df["ajex"].where(df["ajex"] > 0)
    df["adj_price"] = df["prcc_f"] / split_factor
    dividends = df["dvpsx_f"].fillna(0) if "dvpsx_f" in df.columns else 0
    df[RETURN] = 100 * ((df["adj_price"] + dividends / split_factor) / last_year("adj_price") - 1)
    return df


def build_sample(ratios: pd.DataFrame, years, sectors, exclude_financials: bool,
                 market_adjust: bool, winsorize: bool) -> pd.DataFrame:
    """S&P 500 firm-years in the chosen years and sectors that have all six measures."""
    s = ratios[(ratios["sp500"] == 1) & ratios["fyear"].between(*years)]
    s = s[s["sector"].isin(sectors)]
    if exclude_financials:
        s = s[~s["sector"].isin(FINANCIAL_SECTORS)]
    s = s.dropna(subset=ALL_KEYS).copy()
    if winsorize and len(s) >= 20:
        for k in ALL_KEYS:
            lo, hi = s[k].quantile([0.01, 0.99])
            s[k] = s[k].clip(lo, hi)
    if market_adjust:
        # Return relative to the average S&P 500 stock in the same fiscal year
        s[RETURN] = s[RETURN] - s.groupby("fyear")[RETURN].transform("mean")
    return s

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


def ols(y: pd.Series, X: pd.DataFrame) -> dict:
    """Ordinary least squares with an intercept: coefficients, standard errors, t, p and R-squared."""
    Xc = np.column_stack([np.ones(len(X)), X.to_numpy(dtype=float)])
    yv = y.to_numpy(dtype=float)
    n, k = Xc.shape
    beta = np.linalg.lstsq(Xc, yv, rcond=None)[0]
    resid = yv - Xc @ beta
    sse, sst = resid @ resid, ((yv - yv.mean()) ** 2).sum()
    r2 = 1 - sse / sst
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k)
    se = np.sqrt(np.diag(sse / (n - k) * np.linalg.pinv(Xc.T @ Xc)))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    f_p = stats.f.sf((r2 / (k - 1)) / ((1 - r2) / (n - k)), k - 1, n - k)
    # Standardized coefficient: change in return (in std devs) for a 1-std-dev change in the ratio
    std_beta = [np.nan] + [beta[i + 1] * X.iloc[:, i].std() / y.std() for i in range(X.shape[1])]
    table = pd.DataFrame({"Coefficient": beta, "Std error": se, "t-stat": t, "p-value": p,
                          "Standardized": std_beta}, index=["Intercept"] + list(X.columns))
    return {"table": table, "r2": r2, "adj_r2": adj_r2, "n": n, "f_p": f_p}


def return_links(s: pd.DataFrame, method: str) -> pd.DataFrame:
    """For each ratio: its correlation with stock returns and a one-variable regression."""
    rows = []
    for k in RATIO_KEYS:
        r, p = corr_test(s[k], s[RETURN], method)
        fit = stats.linregress(s[k], s[RETURN])
        rows.append({"Ratio": RATIOS[k], "Correlation": r, "p-value": p,
                     "Slope": fit.slope, "R-squared": fit.rvalue ** 2})
    return pd.DataFrame(rows)


def yearly_correlations(s: pd.DataFrame, method: str, min_obs: int = 20) -> pd.DataFrame:
    """Correlation of each ratio with stock returns, fiscal year by fiscal year."""
    years = sorted(s["fyear"].unique())
    out = pd.DataFrame(index=[RATIOS[k] for k in RATIO_KEYS], columns=years, dtype=float)
    for y in years:
        d = s[s["fyear"] == y]
        if len(d) >= min_obs:
            for k in RATIO_KEYS:
                out.loc[RATIOS[k], y] = corr_test(d[k], d[RETURN], method)[0]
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


def in_sentence(k: str) -> str:
    """Name for use mid-sentence: 'net margin', but keep 'ROIC', 'ROA', 'ROE'."""
    name = LABELS[k]
    return name if name.isupper() else name.lower()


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


def correlation_bars(links: pd.DataFrame) -> go.Figure:
    """Horizontal bars: each ratio's correlation with stock returns, blue if positive, red if negative."""
    d = links.iloc[::-1]  # first ratio at the top
    limit = max(0.1, d["Correlation"].abs().max() * 1.3)
    fig = go.Figure(go.Bar(
        x=d["Correlation"], y=d["Ratio"], orientation="h",
        marker=dict(color=[BLUE if r >= 0 else RED for r in d["Correlation"]]),
        text=[f"{r:.2f}{stars(p)}" for r, p in zip(d["Correlation"], d["p-value"])],
        textposition="outside", textfont=dict(color=INK),
        hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    style_fig(fig, height=320, xaxis_title="Correlation with stock return (r)", bargap=0.35)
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
           "for S&P 500 companies. Data: Compustat and CRSP via WRDS.")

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
members = ratios[ratios["sp500"] == 1].dropna(subset=ALL_KEYS)
if members.empty:
    st.error("The data file has no S&P 500 firm-years with all six measures.")
    st.stop()

year_min, year_max = int(members["fyear"].min()), int(members["fyear"].max())
default_start = max(year_min, year_max - 9)

with st.sidebar:
    st.header("Sample")
    years = st.slider("Fiscal years", year_min, year_max, (default_start, year_max))
    exclude_financials = st.checkbox(
        "Exclude financials and real estate", value=True,
        help="Banks, insurers and REITs fund themselves with debt as part of their business, so "
             "invested capital and operating margin mean something different for them.")
    sector_options = sorted(set(members["sector"]) -
                            (set(FINANCIAL_SECTORS) if exclude_financials else set()))
    sectors = st.multiselect("Sectors", sector_options, default=sector_options)

    st.header("Analysis settings")
    market_adjust = st.radio(
        "Stock return", ["Raw", "Market-adjusted"],
        help="Market-adjusted subtracts the average return of the S&P 500 stocks in the sample for "
             "the same fiscal year, so a market-wide boom or crash doesn't drive the results."
    ) == "Market-adjusted"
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

sample = build_sample(ratios, years, sectors, exclude_financials, market_adjust, winsorize)
if len(sample) < 30:
    st.info("Fewer than 30 firm-years match these filters. Widen the year range or add sectors.")
    st.stop()

return_label = "Market-adjusted return" if market_adjust else "Stock return"
k1, k2, k3, k4 = st.columns(4)
k1.metric("Firm-years in sample", f"{len(sample):,}")
k2.metric("Companies", f"{sample['gvkey'].nunique():,}")
k3.metric("Fiscal years", f"{years[0]}-{years[1]}")
k4.metric(f"Median {return_label.lower()}", f"{sample[RETURN].median():.1f}%")

tabs = st.tabs(["Stock returns", "Regression explorer", "Ratio trends", "Data",
                "Concepts & help", "Sources & AI", "Source code"])

# ---------------------------------------------------------------------------
# Tab 1: Stock returns
# ---------------------------------------------------------------------------
with tabs[0]:
    links = return_links(sample, method)
    model = ols(sample[RETURN], sample[RATIO_KEYS].rename(columns=RATIOS))
    r2, adj_r2 = model["r2"], model["adj_r2"]
    best = links.loc[links["R-squared"].idxmax()]

    st.subheader("How each ratio relates to stock returns")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.caption(f"{method} correlation between each ratio and the same fiscal year's "
                   f"{return_label.lower()}. n = {len(sample):,} firm-years. "
                   "Stars: * p<0.10, ** p<0.05, *** p<0.01.")
        st.plotly_chart(correlation_bars(links), theme=None)
    with right:
        st.subheader("Key findings")
        ranked = links.reindex(links["Correlation"].abs().sort_values(ascending=False).index)
        top, low = ranked.iloc[0], ranked.iloc[-1]
        sig = int((links["p-value"] < 0.05).sum())
        st.markdown(
            f"- **Strongest link to stock returns:** {top['Ratio']} "
            f"(r = {top['Correlation']:.2f}, {strength(top['Correlation']).lower()}).\n"
            f"- **Weakest link:** {low['Ratio']} (r = {low['Correlation']:.2f}).\n"
            f"- **{sig} of 5** ratios are significantly related to returns at the 5% level.\n"
            f"- **Best single ratio:** {best['Ratio']} explains {best['R-squared']:.1%} of the "
            f"variation in returns on its own (R²).\n"
            f"- **All five together** explain {r2:.1%} (R² of the multiple regression below).")

    st.dataframe(links, hide_index=True, column_config={
        "Correlation": st.column_config.NumberColumn(format="%.3f"),
        "p-value": st.column_config.NumberColumn(format="%.4f"),
        "Slope": st.column_config.NumberColumn(
            format="%.3f", help="Percentage points of return per 1 pp of the ratio"),
        "R-squared": st.column_config.NumberColumn(format="%.3f")})

    st.divider()
    st.subheader("Multiple regression: stock return on all five ratios")
    st.latex(r"\text{Return}_{i,t} = \alpha + \beta_1 ROIC_{i,t} + \beta_2 NM_{i,t} + "
             r"\beta_3 OM_{i,t} + \beta_4 ROA_{i,t} + \beta_5 ROE_{i,t} + \varepsilon_{i,t}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R-squared", f"{r2:.3f}")
    m2.metric("Adjusted R-squared", f"{adj_r2:.3f}")
    m3.metric("Observations", f"{model['n']:,}")
    m4.metric("F-test p-value", "<0.001" if model["f_p"] < 0.001 else f"{model['f_p']:.3f}")
    st.dataframe(model["table"], column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in model["table"].columns})

    st.markdown("**What the R² tells us**")
    f_text = "below 0.001" if model["f_p"] < 0.001 else f"{model['f_p']:.3f}"
    gain = r2 - best["R-squared"]
    sig_names = [n for n in RATIOS.values() if model["table"].loc[n, "p-value"] < 0.05]
    st.markdown(
        f"- **R² = {r2:.3f}.** Together, the five ratios explain **{r2:.1%}** of the "
        f"differences in {return_label.lower()}s across these S&P 500 firm-years, which is "
        f"{r2_meaning(r2)}. The other **{1 - r2:.1%}** comes from things the ratios don't "
        "measure: news and earnings surprises, changing expectations, risk, interest rates "
        "and market-wide moves.\n"
        f"- **Adjusted R² = {adj_r2:.3f}.** It lowers R² to account for the number of variables. "
        + ("It is close to R², so using five variables doesn't inflate the fit.\n" if adj_r2 >= 0.8 * r2
           else "It is well below R², so part of the fit is noise.\n") +
        f"- **The best single ratio, {best['Ratio']}, has R² = {best['R-squared']:.3f}.** "
        f"Adding the other four raises R² by {100 * gain:.1f} percentage points"
        + (", so they add little new information.\n" if gain < 0.01 else ".\n") +
        f"- **F-test p-value {f_text}.** It tests whether all five coefficients are zero at once. "
        "A small value means the ratios jointly explain some of the variation, even if the share "
        "is small.\n"
        f"- **Individually significant at 5%:** {', '.join(sig_names) if sig_names else 'none'}. "
        "Net margin, operating margin and ROA move closely together (multicollinearity), so a "
        "single coefficient can change sign or lose significance even when the group matters. Use "
        "the one-ratio table above to judge each ratio on its own.\n"
        "- **Context:** in finance, an R² of a few percent for annual returns is normal. Prices "
        "react to new information, and much of a firm's profitability is already expected and "
        "priced in (Lectures 15 to 17).")

    st.divider()
    st.subheader("Does the link hold every year?")
    by_year = yearly_correlations(sample, method)
    if by_year.notna().any().any():
        limit = max(0.3, float(np.nanmax(np.abs(by_year.to_numpy(dtype=float)))))
        st.caption(f"{method} correlation between each ratio and {return_label.lower()}, "
                   "computed separately for each fiscal year (years with at least 20 firms).")
        st.plotly_chart(heatmap(by_year, limit=limit), theme=None)
        positive = (by_year > 0).sum(axis=1)
        counted = by_year.notna().sum(axis=1)
        st.caption("Years with a positive correlation: " +
                   ", ".join(f"{name} {positive[name]} of {counted[name]}" for name in by_year.index) +
                   ". A link that flips sign from year to year is not a reliable signal.")
    else:
        st.info("Not enough firms per year to compute yearly correlations.")

  # ---------------------------------------------------------------------------
# Tab 2: Regression explorer
# ---------------------------------------------------------------------------
with tabs[1]:
    c1, c2 = st.columns(2)
    x_key = c1.selectbox("Explanatory variable (X)", RATIO_KEYS, index=3, format_func=RATIOS.get)
    tickers = sorted(sample["ticker"].astype(str).unique())
    highlight = c2.selectbox("Highlight a company (type its ticker)", ["None"] + tickers)

    d = sample
    fit = stats.linregress(d[x_key], d[RETURN])
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Slope", f"{fit.slope:.3f}")
    m2.metric("R-squared", f"{fit.rvalue ** 2:.3f}")
    m3.metric("Correlation r", f"{fit.rvalue:.3f}")
    m4.metric("p-value", "<0.001" if fit.pvalue < 0.001 else f"{fit.pvalue:.3f}")
    m5.metric("Observations", f"{len(d):,}")

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=d[x_key], y=d[RETURN], mode="markers", name="S&P 500 firm-years",
        marker=dict(color=BLUE, size=6, opacity=0.35),
        customdata=np.stack([d["ticker"], d["fyear"]], axis=-1),
        hovertemplate=(f"<b>%{{customdata[0]}}</b> FY%{{customdata[1]}}<br>"
                       f"{RATIOS[x_key]}: %{{x:.1f}}%<br>{return_label}: %{{y:.1f}}%<extra></extra>")))
    if highlight != "None":
        h = d[d["ticker"] == highlight]
        fig.add_trace(go.Scatter(
            x=h[x_key], y=h[RETURN], mode="markers+text", name=highlight,
            text=h["fyear"].astype(str), textposition="top center", textfont=dict(color=INK_2, size=11),
            marker=dict(color=ORANGE, size=12, line=dict(color="white", width=1.5)),
            hovertemplate=f"<b>{highlight}</b> FY%{{text}}<br>{RATIOS[x_key]}: %{{x:.1f}}%<br>"
                          f"{return_label}: %{{y:.1f}}%<extra></extra>"))
    xs = np.linspace(d[x_key].min(), d[x_key].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=fit.intercept + fit.slope * xs, mode="lines",
                             name="Regression line", line=dict(color=INK, width=2), hoverinfo="skip"))
    style_fig(fig, height=520, xaxis_title=f"{RATIOS[x_key]} (%)", yaxis_title=f"{return_label} (%)",
              legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, theme=None)

    direction = "higher" if fit.slope >= 0 else "lower"
    st.caption(f"Reading the line: across {len(d):,} firm-years, a 1 percentage point higher "
               f"{in_sentence(x_key)} "
               f"goes with a {abs(fit.slope):.2f} pp {direction} {return_label.lower()}, on average. "
               f"R² = {fit.rvalue ** 2:.3f}: this ratio alone explains {fit.rvalue ** 2:.1%} of the "
               f"variation in returns, {r2_meaning(fit.rvalue ** 2)}. Correlation is not causation.")

    st.subheader(f"Average {return_label.lower()} by {RATIOS[x_key]} decile")
    deciles = pd.qcut(d[x_key].rank(method="first"), 10, labels=list(range(1, 11)))
    by_decile = d.groupby(deciles, observed=True).agg(avg_return=(RETURN, "mean"),
                                                      median_ratio=(x_key, "median"),
                                                      firms=(RETURN, "size"))
    fig2 = go.Figure(go.Bar(
        x=[f"D{i}" for i in by_decile.index], y=by_decile["avg_return"], marker=dict(color=BLUE),
        customdata=np.stack([by_decile["median_ratio"], by_decile["firms"]], axis=-1),
        hovertemplate=(f"%{{x}}<br>Median {RATIOS[x_key]}: %{{customdata[0]:.1f}}%<br>"
                       f"Average return: %{{y:.1f}}%<br>Firm-years: %{{customdata[1]}}<extra></extra>")))
    style_fig(fig2, height=360, xaxis_title=f"{RATIOS[x_key]} decile (D1 = lowest 10%, D10 = highest 10%)",
              yaxis_title=f"Average {return_label.lower()} (%)", bargap=0.3)
    fig2.update_xaxes(showgrid=False)
    st.plotly_chart(fig2, theme=None)
    spread = by_decile["avg_return"].iloc[-1] - by_decile["avg_return"].iloc[0]
    st.caption(f"Firm-years are sorted into 10 equal groups by {RATIOS[x_key]}. The top decile's "
               f"average return was {abs(spread):.1f} pp {'higher' if spread >= 0 else 'lower'} than "
               "the bottom decile's. Bars that rise from left to right mean more profitable firms "
               "tended to have better stock years.")

# ---------------------------------------------------------------------------
# Tab 3: Ratio trends
# ---------------------------------------------------------------------------
with tabs[2]:
    trend_key = st.radio("Measure", ALL_KEYS, format_func=LABELS.get, horizontal=True)
    compare = st.selectbox("Compare one company (type its ticker)", ["None"] + tickers,
                           key="trend_company")
    label = return_label if trend_key == RETURN else LABELS[trend_key]

    g = sample.groupby("fyear")[trend_key]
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
        c = sample[sample["ticker"] == compare].sort_values("fyear")
        fig.add_trace(go.Scatter(x=c["fyear"], y=c[trend_key], mode="lines+markers", name=compare,
                                 line=dict(color=ORANGE, width=2), marker=dict(size=8),
                                 hovertemplate=f"{compare} FY%{{x}}<br>{label}: %{{y:.1f}}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    style_fig(fig, height=460, xaxis_title="Fiscal year", yaxis_title=f"{label} (%)",
              legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(dtick=1, showgrid=False)
    st.plotly_chart(fig, theme=None)
    st.caption("The line is the median across S&P 500 firms in the sample; the shaded band holds the "
               "middle 50% (25th to 75th percentile)."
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
               "out of the analysis).")
    search = st.text_input("Filter by ticker or company name")
    show = ratios[(ratios["sp500"] == 1) & ratios["fyear"].between(*years) & ratios["sector"].isin(sectors)]
    if search:
        show = show[show["ticker"].astype(str).str.contains(search, case=False, regex=False)
                    | show["company"].astype(str).str.contains(search, case=False, regex=False)]
    cols = {"ticker": "Ticker", "company": "Company", "sector": "Sector", "fyear": "FY",
            "sale": "Sales", "oiadp": "Op. profit (EBIT)", "ni": "Net income", "at": "Total assets",
            "equity": "Equity", "total_debt": "Total debt", "che": "Cash",
            "invested_capital": "Invested capital", "tax_rate": "Tax rate used", "nopat": "NOPAT",
            "prcc_f": "Price ($/share)", "ajex": "Split factor", **LABELS}
    table = show[list(cols)].rename(columns=cols).sort_values(["Ticker", "FY"])
    table["Tax rate used"] = 100 * table["Tax rate used"]
    money = ["Sales", "Op. profit (EBIT)", "Net income", "Total assets", "Equity", "Total debt",
             "Cash", "Invested capital", "NOPAT"]
    table[money] = table[money].round(0)
    cfg = {c: st.column_config.NumberColumn(format="localized") for c in money}
    cfg |= {c: st.column_config.NumberColumn(format="%.1f%%")
            for c in list(LABELS.values()) + ["Tax rate used"]}
    cfg["FY"] = st.column_config.NumberColumn(format="%d")
    cfg["Price ($/share)"] = st.column_config.NumberColumn(format="%.2f")
    st.caption(f"{len(table):,} rows")
    st.dataframe(table, hide_index=True, column_config=cfg, height=480)
    st.download_button("Download this table (CSV)", table.to_csv(index=False).encode(),
                       file_name="sp500_ratios.csv", mime="text/csv")
    with st.expander("Raw WRDS file (first 1,000 rows)"):
        st.dataframe(funda.head(1000), hide_index=True)

  # ---------------------------------------------------------------------------
# Tab 5: Concepts & help
# ---------------------------------------------------------------------------
with tabs[4]:
    st.header("Key concepts")
    st.markdown("""
**The question.** Do more profitable companies have better stock years? For every S&P 500 company
and fiscal year, the app compares the annual stock return with five profitability ratios from the
same year, and uses regression to measure how much of the variation in returns the ratios explain.
""")

    st.subheader("The five ratios")
    c1, c2 = st.columns(2)
    with c1:
        st.latex(r"ROIC = \frac{NOPAT}{\tfrac{1}{2}(IC_t + IC_{t-1})}")
        st.latex(r"NOPAT = \text{Operating profit} \times (1 - \text{tax rate})")
        st.latex(r"IC = \text{ST debt} + \text{LT debt} + \text{Shareholders' equity} - \text{Cash}")
        st.latex(r"\text{Net margin} = \frac{\text{Net income}}{\text{Sales}} \qquad "
                 r"\text{Operating margin} = \frac{EBIT}{\text{Sales}}")
        st.latex(r"ROA = \frac{\text{Net income}}{\text{Total assets}} \qquad "
                 r"ROE = \frac{\text{Net income}}{\text{Shareholders' equity}}")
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
""")

    st.subheader("Stock returns")
    st.latex(r"R_t = \frac{P_t / A_t + D_t / A_t}{P_{t-1} / A_{t-1}} - 1")
    st.markdown("""
- **P** is the share price at fiscal year-end, **D** is dividends per share and **A** is Compustat's
  split adjustment factor. Dividing by A keeps a stock split from looking like a price crash.
- The return covers the same fiscal year as the ratios, so each company is measured over its own year.
- **Market-adjusted return** (sidebar) subtracts the average return of the sample's S&P 500 stocks in
  the same fiscal year. It removes market-wide booms and crashes and asks: did more profitable firms
  beat other S&P 500 stocks that year?
""")

    st.subheader("Regression and R²")
    st.latex(r"\text{Return}_{i,t} = \alpha + \beta \times \text{Ratio}_{i,t} + \varepsilon_{i,t}")
    st.markdown("""
- **Slope (β):** how many percentage points the return changes, on average, for a 1 percentage point
  higher ratio.
- **R² (0 to 1):** the share of the variation in returns that the ratio, or ratios, explain. R² = 0.04
  means 4% of the differences in returns line up with the ratios and 96% come from other things.
- **Adjusted R²:** R² lowered for the number of variables, so adding variables can't raise it by luck.
- **p-value:** the chance of a relationship this strong if the true slope were zero. With five ratios
  tested, there's about a 40% chance that at least one looks significant at 10% by luck alone, the
  data-mining problem from Lecture 18.
- **F-test:** tests whether all five slopes are zero at the same time.
- **Standardized coefficient:** the change in return, in standard deviations, for a one standard
  deviation change in the ratio. It lets you compare ratios measured on different scales.
- **Multicollinearity:** net margin, operating margin and ROA move closely together, so in the
  multiple regression their individual coefficients are unstable. Judge them jointly (R², F-test) or
  one at a time (the single-ratio table).
""")

    st.subheader("Why the link may be weak")
    st.markdown("""
- In an efficient market, prices already reflect the profitability investors expect, so returns
  respond to **surprises**, not to the level of profitability (Lectures 15 to 17).
- Highly profitable firms often already trade at high multiples. Price-to-book equals ROE times P/E
  (Lecture 16), so a high ROE is usually priced in.
- A few percent of R² is still meaningful for annual returns. Finding a reliable signal is hard, and
  a pattern found in past data may not repeat (Lecture 18).
""")

    st.subheader("Sample choices and caveats")
    st.markdown("""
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
1. **Sidebar, Sample:** choose fiscal years and sectors. The default is the last 10 years without
   financials and real estate.
2. **Sidebar, Analysis settings:** choose raw or market-adjusted returns, Pearson or Spearman
   correlation, and whether to winsorize.
3. **Stock returns tab:** start with the correlation bars and key findings, then read the multiple
   regression and its R². The yearly heatmap shows whether the link is stable.
4. **Regression explorer:** pick one ratio to see the scatter plot, regression line and average
   return by decile. Type a ticker to highlight one company.
5. **Ratio trends:** the S&P 500 median of each measure over time, with any company for comparison.
6. **Data:** every number used, with a search box and a CSV download.

**Hints**
- Switch to market-adjusted returns and see whether the relationships survive.
- If a result changes a lot between Pearson and Spearman, or with winsorizing off, a few extreme
  firm-years are driving it.
- Compare the decile chart with the R²: a clear pattern across deciles can still come with a low R²,
  because individual stocks vary a lot around the averages.
""")

# ---------------------------------------------------------------------------
# Tab 6: Sources & AI
# ---------------------------------------------------------------------------
with tabs[5]:
    st.header("Sources")
    st.markdown(f"""
**Data** (Wharton Research Data Services, downloaded in {DATA_DOWNLOADED} with `wrds_sp500_extract.py`)
- CRSP S&P 500 constituents: which stocks were in the S&P 500, and when.
- CRSP/Compustat Merged (CCM) link table: matches CRSP's PERMNO to Compustat's GVKEY.
- Compustat North America, Fundamentals Annual (S&P Global Market Intelligence): `sale`, `oiadp`, `pi`,
  `txt`, `ni`, `at`, `che`, `dlc`, `dltt`, `seq`, `ceq`, `prcc_f`, `ajex`, `dvpsx_f`. Standard screens:
  consolidated (C), industrial format (INDL), standardized (STD), domestic population (D).
- Compustat company header: GICS sector (`gsector`).
- Loaded file: {funda['gvkey'].nunique():,} companies, FY{funda['fyear'].min()} to FY{funda['fyear'].max()}.

**Course materials**
- AC420 Intro to Financial Analytics, Boston University, Prof. Peter Wysocki. Lectures 15 and 16
  (fundamental analysis, valuation and market multiples), 17 and 18 (measuring investment performance,
  market reactions to earnings, backtesting and data-mining cautions).
- Assignment #5 (Streamlit Sharpe ratio app) for the GitHub and Streamlit Community Cloud workflow,
  and the course example app (ac420example.streamlit.app) for the source-code tab.

**Concepts**
- Ratio definitions as specified in the project proposal.
- ROIC and DuPont concepts as covered in standard valuation texts, such as Koller, Goedhart and
  Wessels, *Valuation: Measuring and Managing the Value of Companies* (McKinsey & Company).

**Software**
- Python, Streamlit, pandas, NumPy, SciPy (correlations, regressions and tests), Plotly (charts) and
  the `wrds` Python package (data download).

**Code repository**: [{GITHUB_URL}]({GITHUB_URL})
""")
    st.header("Use of AI")
    st.markdown("""
- **Claude (Anthropic)** was used to plan the app and to write a step-by-step build guide,
  including the Python code and the explanatory text in the Concepts tab.
- We downloaded the data from WRDS, built and deployed the app by following the guide, and checked
  the calculations against company annual reports.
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
