import pandas as pd
import yfinance as yf

from src.config import TICKERS, START_DATE, END_DATE
from src.data import clean_prices

def download_adj_close(tickers, start, end=None) -> pd.DataFrame:
    df = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        group_by="column",
    )

    if isinstance(df.columns, pd.MultiIndex):
        prices = df["Adj Close"].copy()
    else:
        prices = df[["Adj Close"]].rename(columns={"Adj Close": tickers[0]})

    prices.index.name = "Date"
    return prices

def main():
    prices_raw = download_adj_close(TICKERS, START_DATE, END_DATE)
    prices_clean = clean_prices(prices_raw)

    prices_raw.to_csv("data/raw/prices_raw.csv")
    prices_clean.to_csv("data/processed/prices_clean.csv")

    print("Saved:")
    print(f"  data/raw/prices_raw.csv         shape={prices_raw.shape}")
    print(f"  data/processed/prices_clean.csv shape={prices_clean.shape}")
    print("Tickers kept:", list(prices_clean.columns))

if __name__ == "__main__":
    main()
