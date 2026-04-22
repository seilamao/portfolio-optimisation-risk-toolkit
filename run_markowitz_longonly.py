import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.analytics import log_returns, mean_cov
from src.optimisation import (
    min_variance_weights,
    tangency_weights,
)
from src.optimisation_constrained import (
    long_only_min_variance,
    long_only_max_sharpe,
    long_only_efficient_frontier,
    portfolio_return,
    portfolio_vol,
)

def plot_weights(w: np.ndarray, tickers: list[str], title: str, outpath: str):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(tickers, w)
    ax.set_title(title)
    ax.set_ylabel("Weight")
    ax.set_xticks(range(len(tickers)))  # fixes your tick warning
    ax.set_xticklabels(tickers, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)

def main():
    prices = pd.read_csv(
        "data/processed/prices_clean.csv",
        parse_dates=["Date"],
        index_col="Date"
    )
    returns = log_returns(prices)
    mu, sigma, tickers = mean_cov(returns, annualise=True)

    rf = 0.02

    # --- Unconstrained (already done, but we compare)
    w_mv_uc = min_variance_weights(sigma)
    w_tan_uc = tangency_weights(mu, sigma, rf=rf)

    # --- Long-only constrained
    w_mv_lo = long_only_min_variance(sigma)
    w_tan_lo = long_only_max_sharpe(mu, sigma, rf=rf)

    # Summaries
    def stats(name, w):
        ret = portfolio_return(w, mu)
        vol = portfolio_vol(w, sigma)
        sharpe = (ret - rf) / vol if vol > 1e-12 else np.nan
        print(f"{name:<14} return={ret:.4f}  vol={vol:.4f}  Sharpe={sharpe:.4f}")

    print("\n=== Portfolio summary (annualised) ===")
    stats("MinVar (UC)", w_mv_uc)
    stats("Tangency (UC)", w_tan_uc)
    stats("MinVar (LO)", w_mv_lo)
    stats("Tangency (LO)", w_tan_lo)

    # Save weights table
    weights_df = pd.DataFrame(
        {
            "MinVar_UC": w_mv_uc,
            "Tangency_UC": w_tan_uc,
            "MinVar_LO": w_mv_lo,
            "Tangency_LO": w_tan_lo,
        },
        index=tickers
    )
    weights_df.to_csv("outputs/tables/markowitz_weights_longonly_comparison.csv")

    # Efficient frontier (long-only)
    targets = np.linspace(mu.min(), mu.max(), 60)
    W, vols, rets, ok = long_only_efficient_frontier(mu, sigma, targets)

    # Plot frontier (only successful points)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(vols[ok], rets[ok], label="Efficient Frontier (Long-only)")

    # Mark LO points
    mv_ret_lo = portfolio_return(w_mv_lo, mu)
    mv_vol_lo = portfolio_vol(w_mv_lo, sigma)
    tan_ret_lo = portfolio_return(w_tan_lo, mu)
    tan_vol_lo = portfolio_vol(w_tan_lo, sigma)

    ax.scatter([mv_vol_lo], [mv_ret_lo], label="MinVar (LO)")
    ax.scatter([tan_vol_lo], [tan_ret_lo], label="Max Sharpe (LO)")

    ax.set_xlabel("Volatility (annualised)")
    ax.set_ylabel("Expected return (annualised)")
    ax.set_title("Efficient Frontier (Long-only)")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/figures/efficient_frontier_longonly.png")
    plt.close(fig)

    # Weight plots
    plot_weights(w_mv_lo, tickers, "Minimum Variance Weights (Long-only)", "outputs/figures/weights_min_variance_longonly.png")
    plot_weights(w_tan_lo, tickers, "Tangency Weights (Long-only)", "outputs/figures/weights_tangency_longonly.png")

    print("\nSaved:")
    print("  outputs/tables/markowitz_weights_longonly_comparison.csv")
    print("  outputs/figures/efficient_frontier_longonly.png")
    print("  outputs/figures/weights_min_variance_longonly.png")
    print("  outputs/figures/weights_tangency_longonly.png")

    # Quick check: non-negativity
    print("\nChecks:")
    print("MinVar (LO) min weight:", float(np.min(w_mv_lo)))
    print("Tangency (LO) min weight:", float(np.min(w_tan_lo)))

if __name__ == "__main__":
    main()