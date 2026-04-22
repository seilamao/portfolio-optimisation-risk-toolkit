import numpy as np
import pandas as pd

from src.analytics import log_returns, mean_cov, corr_matrix
from src.plots import plot_corr_heatmap

def main():
    prices = pd.read_csv(
        "data/processed/prices_clean.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    returns = log_returns(prices)

    mu, sigma, tickers = mean_cov(returns, annualise=True)
    corr = corr_matrix(returns)

    returns.describe().to_csv("outputs/tables/returns_summary.csv")
    pd.DataFrame(sigma, index=tickers, columns=tickers).to_csv("outputs/tables/covariance_matrix.csv")
    corr.to_csv("outputs/tables/correlation_matrix.csv")

    fig = plot_corr_heatmap(corr)
    fig.savefig("outputs/figures/correlation_heatmap.png")

    print("Saved outputs to outputs/tables and outputs/figures")

    print("\nSanity checks:")
    print("Covariance symmetric:", np.allclose(sigma, sigma.T, atol=1e-10))
    print("Correlation diag ~ 1:", np.allclose(np.diag(corr.values), 1.0, atol=1e-8))

    mu_series = pd.Series(mu, index=tickers).sort_values(ascending=False)
    print("\nAnnualised expected returns (sorted):")
    print(mu_series)

    print("\nReturns matrix shape:", returns.shape)

if __name__ == "__main__":
    main()
