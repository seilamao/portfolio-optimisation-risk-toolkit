import pandas as pd

def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.sort_index()

    min_non_nan = int(0.98 * len(prices))
    prices = prices.dropna(axis=1, thresh=min_non_nan)

    prices = prices.ffill(limit=3)

    prices = prices.dropna(axis=0, how="any")
    return prices
