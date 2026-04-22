import numpy as np
import pandas as pd

TRADING_DAYS = 252

def equity_curve(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()

def drawdown(curve: pd.Series) -> pd.Series:
    peak = curve.cummax()
    return curve / peak - 1.0

def annualised_vol(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))

def annualised_return(returns: pd.Series) -> float:
    # geometric annualised return
    curve = equity_curve(returns)
    total = float(curve.iloc[-1])
    years = len(returns) / TRADING_DAYS
    return total ** (1.0 / years) - 1.0

def sharpe_ratio(returns: pd.Series, rf_annual: float = 0.02) -> float:
    rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS) - 1.0
    excess = returns - rf_daily
    vol = excess.std(ddof=1) * np.sqrt(TRADING_DAYS)
    if vol < 1e-12:
        return np.nan
    return float(excess.mean() * TRADING_DAYS / vol)

def max_drawdown(returns: pd.Series) -> float:
    curve = equity_curve(returns)
    dd = drawdown(curve)
    return float(dd.min())

def performance_table(returns_dict: dict, rf_annual: float = 0.02) -> pd.DataFrame:
    rows = []
    for name, r in returns_dict.items():
        rows.append({
            "Strategy": name,
            "CAGR": annualised_return(r),
            "Vol": annualised_vol(r),
            "Sharpe": sharpe_ratio(r, rf_annual=rf_annual),
            "MaxDrawdown": max_drawdown(r),
        })
    df = pd.DataFrame(rows).set_index("Strategy")
    return df