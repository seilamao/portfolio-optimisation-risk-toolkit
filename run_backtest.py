import pandas as pd
import matplotlib.pyplot as plt

from src.analytics import log_returns
from src.backtest import backtest_rolling, backtest_equal_weight
from src.performance import equity_curve, drawdown, performance_table

def main():
    prices = pd.read_csv(
        "data/processed/prices_clean.csv",
        parse_dates=["Date"],
        index_col="Date"
    )

    returns = log_returns(prices)

    rf = 0.02

    r_tan, w_tan = backtest_rolling(returns, strategy="tangency_lo", rf_annual=rf, window_days=252)
    r_mv, w_mv = backtest_rolling(returns, strategy="minvar_lo", rf_annual=rf, window_days=252)
    r_eq = backtest_equal_weight(returns).loc[r_tan.index]  # align dates

    # Save weights
    w_tan.to_csv("outputs/tables/weights_rolling_tangency_longonly.csv")
    w_mv.to_csv("outputs/tables/weights_rolling_minvar_longonly.csv")

    # Performance table
    perf = performance_table(
        {"Tangency (LO)": r_tan, "MinVar (LO)": r_mv, "Equal-Weight": r_eq},
        rf_annual=rf
    )
    perf.to_csv("outputs/tables/backtest_performance.csv")
    print("\nBacktest performance (annualised):")
    print(perf)

    # Equity curves
    c_tan = equity_curve(r_tan)
    c_mv = equity_curve(r_mv)
    c_eq = equity_curve(r_eq)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(c_tan.index, c_tan.values, label="Tangency (LO)")
    ax.plot(c_mv.index, c_mv.values, label="MinVar (LO)")
    ax.plot(c_eq.index, c_eq.values, label="Equal-Weight")
    ax.set_title("Rolling Backtest: Cumulative Returns")
    ax.set_ylabel("Growth of £1")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/figures/backtest_cumulative_returns.png")
    plt.close(fig)

    # Drawdowns
    dd_tan = drawdown(c_tan)
    dd_mv = drawdown(c_mv)
    dd_eq = drawdown(c_eq)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(dd_tan.index, dd_tan.values, label="Tangency (LO)")
    ax.plot(dd_mv.index, dd_mv.values, label="MinVar (LO)")
    ax.plot(dd_eq.index, dd_eq.values, label="Equal-Weight")
    ax.set_title("Rolling Backtest: Drawdowns")
    ax.set_ylabel("Drawdown")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/figures/backtest_drawdowns.png")
    plt.close(fig)

    print("\nSaved:")
    print("  outputs/tables/backtest_performance.csv")
    print("  outputs/figures/backtest_cumulative_returns.png")
    print("  outputs/figures/backtest_drawdowns.png")
    print("  outputs/tables/weights_rolling_tangency_longonly.csv")
    print("  outputs/tables/weights_rolling_minvar_longonly.csv")

if __name__ == "__main__":
    main()