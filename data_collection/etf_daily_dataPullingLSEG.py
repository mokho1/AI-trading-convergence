import lseg.data as ld
import pandas as pd

rics = ["QQQ.O", "SPY.P", "TLT.OQ", "GLD.P", "LQD.P"]
start = pd.Timestamp("2010-01-01")
end = pd.Timestamp("2026-11-29")

price_fields = {
    "OPEN_PRC": "open",
    "HIGH_1": "high",
    "LOW_1": "low",
    "TRDPRC_1": "close",
    "ACVOL_UNS": "share_volume",
    "BID": "bid",
    "ASK": "ask",
}
frames = []

import warnings

warnings.filterwarnings(
    "ignore",
    message=r"The 'generic' unit for NumPy timedelta is deprecated",
    category=DeprecationWarning,
)

ld.open_session(name="desktop.workspace")

try:
    for ric in rics:
        for year in range(start.year, end.year + 1):
            first = max(start, pd.Timestamp(year, 1, 1))
            last = min(end, pd.Timestamp(year, 12, 31))

            prices = ld.get_history(
                universe=ric,
                fields=list(price_fields),
                interval="daily",
                start=first.strftime("%Y-%m-%d"),
                # Request one extra day, then trim to the desired window.
                end=(last + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                adjustments=["unadjusted"],
            )

            if prices.empty or "TRDPRC_1" not in prices.columns:
                raise ValueError(f"No closing prices returned for {ric} in {year}")

            prices = prices.reindex(columns=list(price_fields))
            prices = prices.rename(columns=price_fields)
            prices.index = pd.to_datetime(prices.index).normalize()
            prices = prices.rename_axis("date").reset_index()
            prices = prices.loc[prices["date"].between(first, last)]

            returns = ld.get_data(
                universe=[ric],
                fields=["TR.TotalReturn1D.date", "TR.TotalReturn1D"],
                parameters={
                    "SDate": first.strftime("%Y-%m-%d"),
                    "EDate": last.strftime("%Y-%m-%d"),
                    "Frq": "D",
                },
            ).rename(columns={"Date": "date", "Daily Total Return": "return_pct"})

            returns["date"] = pd.to_datetime(returns["date"]).dt.normalize()
            returns = returns.dropna(subset=["date"])
            returns["daily_total_return"] = (
                pd.to_numeric(returns["return_pct"], errors="coerce") / 100
            )

            daily = prices.merge(
                returns[["date", "daily_total_return"]],
                on="date",
                how="outer",
                validate="one_to_one",
            )
            daily["ric"] = ric
            daily["ticker"] = ric.split(".")[0]
            frames.append(daily)
            print(f"{ric} {year}: {len(daily)} rows")
finally:
    ld.close_session()

data = pd.concat(frames, ignore_index=True).sort_values(["ticker", "date"])

# Never compound across a missing return or a missing closing price.
bad = data.loc[
    data["close"].isna()
    | data["daily_total_return"].isna()
    | data["daily_total_return"].le(-1),
    ["ticker", "date", "close", "daily_total_return"],
]
if not bad.empty:
    raise ValueError(f"Check missing or invalid price/return rows:\n{bad.head(15)}")

growth = (1 + data["daily_total_return"]).groupby(data["ticker"]).cumprod()
last_growth = growth.groupby(data["ticker"]).transform("last")
last_close = data.groupby("ticker")["close"].transform("last")
data["adjusted_close"] = last_close * growth / last_growth

columns = [
    "date", "ticker", "ric", "open", "high", "low", "close",
    "adjusted_close", "share_volume", "bid", "ask", "daily_total_return",
]
data.to_csv("etf_daily_market_data_2010_2026.csv", columns=columns, index=False)

print("\nMissing market fields by ETF")
print(data[["ticker", "open", "high", "low", "share_volume", "bid", "ask"]]
      .set_index("ticker").isna().groupby(level=0).sum())