import pandas as pd

from src.analytics import log_returns
from src.backtest import backtest_rolling, backtest_equal_weight
from src.risk import historical_var, historical_es, gaussian_var

def risk_table(returns_dict: dict, alphas=(0.95, 0.99)) -> pd.DataFrame:
    rows = []
    for name, r in returns_dict.items():
        for a in alphas:
            rows.append({
                "Strategy": name,
                "Alpha": a,
                "Hist_VaR": historical_var(r, alpha=a),
                "Gauss_VaR": gaussian_var(r, alpha=a),
                "Hist_ES": historical_es(r, alpha=a),
            })
    return pd.DataFrame(rows)

def main():
    prices = pd.read_csv(
        "data/processed/prices_clean.csv",
        parse_dates=["Date"],
        index_col="Date"
    )
    returns = log_returns(prices)

    rf = 0.02

    # Use the same backtests as before so results match your Step 5
    r_tan, _ = backtest_rolling(returns, strategy="tangency_lo", rf_annual=rf, window_days=252)
    r_mv, _ = backtest_rolling(returns, strategy="minvar_lo", rf_annual=rf, window_days=252)
    r_eq = backtest_equal_weight(returns).loc[r_tan.index]

    tbl = risk_table(
        {"Tangency (LO)": r_tan, "MinVar (LO)": r_mv, "Equal-Weight": r_eq},
        alphas=(0.95, 0.99)
    )

    # Save
    tbl.to_csv("outputs/tables/risk_var_es.csv", index=False)

    print("\nVaR/ES are daily loss numbers (positive = loss).")
    print(tbl)

    # Quick comparison: how much Gaussian underestimates tail risk?
    # (Often Hist_ES > Gauss_VaR if fat tails)
    print("\nSaved: outputs/tables/risk_var_es.csv")

if __name__ == "__main__":
    main()