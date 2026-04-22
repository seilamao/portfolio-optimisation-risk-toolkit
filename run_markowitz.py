import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.analytics import log_returns, mean_cov
from src.optimisation import (
    min_variance_weights,
    tangency_weights,
    efficient_frontier,
    portfolio_return,
    portfolio_vol,
)

def plot_weights(w: np.ndarray, tickers: list[str], title: str, outpath: str):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(tickers, w)
    ax.set_title(title)
    ax.set_ylabel("Weight")
    ax.set_xticklabels(tickers, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)

def main():
    # 1) Load prices -> returns -> (mu, Sigma)
    prices = pd.read_csv(
        "data/processed/prices_clean.csv",
        parse_dates=["Date"],
        index_col="Date"
    )
    returns = log_returns(prices)
    mu, sigma, tickers = mean_cov(returns, annualise=True)

    # Risk-free rate for Sharpe (annual). You can change this.
    rf = 0.02

    # 2) Compute Markowitz portfolios
    w_mv = min_variance_weights(sigma)
    w_tan = tangency_weights(mu, sigma, rf=rf)

    # 3) Summarise portfolios
    mv_ret = portfolio_return(w_mv, mu)
    mv_vol = portfolio_vol(w_mv, sigma)

    tan_ret = portfolio_return(w_tan, mu)
    tan_vol = portfolio_vol(w_tan, sigma)
    tan_sharpe = (tan_ret - rf) / tan_vol

    summary = pd.DataFrame(
        {
            "MinVar": w_mv,
            "Tangency": w_tan,
        },
        index=tickers
    )

    summary.to_csv("outputs/tables/markowitz_weights.csv")

    print("\n=== Portfolio summary (annualised) ===")
    print(f"MinVar:    return={mv_ret:.4f}  vol={mv_vol:.4f}")
    print(f"Tangency:  return={tan_ret:.4f}  vol={tan_vol:.4f}  Sharpe={tan_sharpe:.4f}")

    # 4) Efficient frontier
    # Target returns grid between low and high expected returns
    targets = np.linspace(mu.min(), mu.max(), 60)
    W, vols, rets = efficient_frontier(mu, sigma, targets)

    # 5) Plot efficient frontier + mark MV and Tangency points
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(vols, rets, label="Efficient Frontier")

    ax.scatter([mv_vol], [mv_ret], marker="o", label="Minimum Variance")
    ax.scatter([tan_vol], [tan_ret], marker="o", label="Max Sharpe (Tangency)")

    ax.set_xlabel("Volatility (annualised)")
    ax.set_ylabel("Expected return (annualised)")
    ax.set_title("Efficient Frontier (Unconstrained)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/figures/efficient_frontier.png")
    plt.close(fig)

    # 6) Plot weights
    plot_weights(w_mv, tickers, "Minimum Variance Portfolio Weights", "outputs/figures/weights_min_variance.png")
    plot_weights(w_tan, tickers, "Tangency (Max Sharpe) Portfolio Weights", "outputs/figures/weights_tangency.png")

    print("\nSaved:")
    print("  outputs/tables/markowitz_weights.csv")
    print("  outputs/figures/efficient_frontier.png")
    print("  outputs/figures/weights_min_variance.png")
    print("  outputs/figures/weights_tangency.png")

    # Optional: show top absolute weights in terminal
    print("\nTop weights (Tangency) by absolute value:")
    s = pd.Series(w_tan, index=tickers).reindex(tickers)
    print(s.reindex(s.abs().sort_values(ascending=False).index).head(5))

if __name__ == "__main__":
    main()
