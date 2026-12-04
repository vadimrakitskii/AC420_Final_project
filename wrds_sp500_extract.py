"""
wrds_sp500_extract.py
Pull S&P 500 company data from WRDS for the stock-returns app.

Run it once on WRDS JupyterHub (or Google Colab after: pip install wrds).
It saves sp500_funda.csv: Compustat annual data for every company that was
in the S&P 500 at any time since 2005, with sp500 = 1 for the fiscal years
when the company was in the index at fiscal year-end.

Sources on WRDS
  CRSP S&P 500 constituents   which stocks were in the index, and when
  CRSP/Compustat Merged link  turns CRSP's PERMNO into Compustat's GVKEY
  Compustat funda             annual financial statements and share prices
  Compustat company           GICS sector
"""

import pandas as pd
import wrds

START = "2005-01-01"   # first fiscal year-end to analyze
FIRST_FYEAR = 2004     # one year earlier, for average balances and returns
ITEMS = ["sale", "oiadp", "pi", "txt", "ni", "at", "che", "dlc", "dltt", "seq", "ceq",
         "prcc_f", "ajex", "dvpsx_f"]
OPEN_END = pd.Timestamp("2099-12-31")


def get_members(db) -> pd.DataFrame:
    """S&P 500 membership spells from CRSP: one row per stock and spell."""
    tables = [("crsp.dsp500list_v2", "mbrstartdt", "mbrenddt"),
              ("crsp_a_indexes.dsp500list_v2", "mbrstartdt", "mbrenddt"),
              ("crsp.dsp500list", "start", "ending")]
    for table, start, end in tables:
        try:
            members = db.raw_sql(f"SELECT permno, {start} AS start, {end} AS ending "
                                 f"FROM {table} WHERE {end} >= '{START}'",
                                 date_cols=["start", "ending"])
            print(f"Membership from {table}: {members['permno'].nunique()} stocks")
            # Current members end on CRSP's last update date: treat them as still in the index
            members.loc[members["ending"] == members["ending"].max(), "ending"] = OPEN_END
            return members
        except Exception as exc:
            try:
                db.connection.rollback()  # clear the failed query before trying the next table
            except Exception:
                pass
            print(f"{table} not available ({type(exc).__name__}), trying the next one")
    raise RuntimeError("No CRSP S&P 500 constituents table found. Check your CRSP subscription.")


def get_links(db) -> pd.DataFrame:
    """CRSP/Compustat Merged link table: PERMNO -> GVKEY, with the dates each link is valid."""
    links = db.raw_sql("SELECT gvkey, lpermno AS permno, linkdt, linkenddt "
                       "FROM crsp.ccmxpf_lnkhist "
                       "WHERE linktype IN ('LU', 'LC') AND linkprim IN ('P', 'C')",
                       date_cols=["linkdt", "linkenddt"])
    links["linkenddt"] = links["linkenddt"].fillna(OPEN_END)
    return links


def flag_members(funda: pd.DataFrame, members: pd.DataFrame, links: pd.DataFrame) -> pd.Series:
    """1 if the company was in the S&P 500 on its fiscal year-end date (datadate), else 0."""
    members = members.assign(permno=members["permno"].astype("Int64"))
    links = links.assign(permno=links["permno"].astype("Int64"))
    spells = members.merge(links, on="permno")
    m = funda[["gvkey", "datadate"]].reset_index().merge(spells, on="gvkey")
    inside = (m["datadate"].between(m["start"], m["ending"])
              & m["datadate"].between(m["linkdt"], m["linkenddt"]))
    in_index = set(m.loc[inside, "index"])
    return pd.Series(funda.index.isin(in_index).astype(int), index=funda.index)


def main() -> None:
    db = wrds.Connection()  # on WRDS JupyterHub this uses your WRDS login
    members = get_members(db)
    links = get_links(db)
    spells = members.assign(permno=members["permno"].astype("Int64")).merge(
        links.assign(permno=links["permno"].astype("Int64")), on="permno")
    gvkeys = ", ".join(f"'{g}'" for g in sorted(spells["gvkey"].unique()))
    columns = ", ".join(ITEMS)

    funda = db.raw_sql(f"""
        SELECT gvkey, tic, conm, datadate, fyear, fyr, {columns}
        FROM comp.funda
        WHERE gvkey IN ({gvkeys})
          AND indfmt = 'INDL' AND datafmt = 'STD' AND popsrc = 'D' AND consol = 'C'
          AND fyear >= {FIRST_FYEAR}
    """, date_cols=["datadate"])
    sectors = db.raw_sql(f"SELECT gvkey, gsector, sic FROM comp.company WHERE gvkey IN ({gvkeys})")
    db.close()

    funda = funda.merge(sectors, on="gvkey", how="left")
    funda = funda.sort_values(["gvkey", "fyear", "datadate"]).drop_duplicates(["gvkey", "fyear"], keep="last")
    funda = funda.reset_index(drop=True)
    funda["sp500"] = flag_members(funda, members, links)

    funda.to_csv("sp500_funda.csv", index=False)
    per_year = funda[funda["sp500"] == 1].groupby("fyear")["gvkey"].nunique()
    print(f"Saved {len(funda):,} firm-years for {funda['gvkey'].nunique():,} companies to sp500_funda.csv")
    print("S&P 500 members per fiscal year (should be close to 500):")
    print(per_year.tail(12).to_string())


if __name__ == "__main__":
    main()
