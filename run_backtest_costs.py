import pandas as pd
import matplotlib.pyplot as plt

from src.analytics import log_returns
from src.backtest import backtest_equal_weight
from src.backtest_costs import backtest_rolling_with_costs
from src.performance import equity_curve, drawdown, performance_table

def main():
    prices = pd.read_csv(
        "data/processed/prices_clean.csv",
        parse_dates=["Date"],
        index_col="Date"
    )
    returns = log_returns(prices)

    rf = 0.02
    cost_rate = 0.0015  # 15 bps

    # Tangency (LO): gross + net
    g_tan, n_tan, w_tan, to_tan, c_tan = backtest_rolling_with_costs(
        returns, strategy="tangency_lo", rf_annual=rf, window_days=252, cost_rate=cost_rate
    )

    # MinVar (LO): gross + net
    g_mv, n_mv, w_mv, to_mv, c_mv = backtest_rolling_with_costs(
        returns, strategy="minvar_lo", rf_annual=rf, window_days=252, cost_rate=cost_rate
    )

    # Equal-weight (no rebalance costs modelled here; you can extend later)
    r_eq = backtest_equal_weight(returns).loc[g_tan.index]

    # Save tables
    w_tan.to_csv("outputs/tables/weights_rolling_tangency_longonly.csv")
    w_mv.to_csv("outputs/tables/weights_rolling_minvar_longonly.csv")
    to_tan.to_csv("outputs/tables/turnover_tangency_longonly.csv")
    to_mv.to_csv("outputs/tables/turnover_minvar_longonly.csv")
    c_tan.to_csv("outputs/tables/costs_tangency_longonly.csv")
    c_mv.to_csv("outputs/tables/costs_minvar_longonly.csv")

    # Performance comparison
    perf = performance_table(
        {
            "Tangency Gross": g_tan,
            "Tangency Net": n_tan,
            "MinVar Gross": g_mv,
            "MinVar Net": n_mv,
            "Equal-Weight": r_eq,
        },
        rf_annual=rf
    )
    perf.to_csv("outputs/tables/backtest_performance_gross_vs_net.csv")
    print("\nPerformance (annualised):")
    print(perf)

    # Turnover summary
    turnover_summary = pd.DataFrame({
        "AvgTurnover": [to_tan.mean(), to_mv.mean()],
        "MedTurnover": [to_tan.median(), to_mv.median()],
        "MaxTurnover": [to_tan.max(), to_mv.max()],
        "AvgCost": [c_tan.mean(), c_mv.mean()],
    }, index=["Tangency (LO)", "MinVar (LO)"])
    turnover_summary.to_csv("outputs/tables/turnover_summary.csv")
    print("\nTurnover summary:")
    print(turnover_summary)

    # Plot equity curves (gross vs net)
    c_g_tan = equity_curve(g_tan)
    c_n_tan = equity_curve(n_tan)
    c_g_mv = equity_curve(g_mv)
    c_n_mv = equity_curve(n_mv)
    c_eq = equity_curve(r_eq)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(c_g_tan.index, c_g_tan.values, label="Tangency Gross")
    ax.plot(c_n_tan.index, c_n_tan.values, label="Tangency Net")
    ax.plot(c_g_mv.index, c_g_mv.values, label="MinVar Gross")
    ax.plot(c_n_mv.index, c_n_mv.values, label="MinVar Net")
    ax.plot(c_eq.index, c_eq.values, label="Equal-Weight")
    ax.set_title("Cumulative Returns: Gross vs Net (Transaction Costs)")
    ax.set_ylabel("Growth of £1")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/figures/backtest_gross_vs_net.png")
    plt.close(fig)

    # Plot drawdowns (net versions + equal-weight)
    dd_tan = drawdown(c_n_tan)
    dd_mv = drawdown(c_n_mv)
    dd_eq = drawdown(c_eq)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(dd_tan.index, dd_tan.values, label="Tangency Net")
    ax.plot(dd_mv.index, dd_mv.values, label="MinVar Net")
    ax.plot(dd_eq.index, dd_eq.values, label="Equal-Weight")
    ax.set_title("Drawdowns: Net of Transaction Costs")
    ax.set_ylabel("Drawdown")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig("outputs/figures/backtest_drawdowns_net.png")
    plt.close(fig)

    print("\nSaved:")
    print("  outputs/tables/backtest_performance_gross_vs_net.csv")
    print("  outputs/tables/turnover_summary.csv")
    print("  outputs/figures/backtest_gross_vs_net.png")
    print("  outputs/figures/backtest_drawdowns_net.png")

if __name__ == "__main__":
    main()