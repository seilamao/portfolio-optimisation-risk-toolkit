# Robust Portfolio Optimisation Under Transaction Costs

## Technical Report

[View Full Report (PDF)](report/Robust_Portfolio_Optimisation_Under_Estimation_Error_and_Transaction_Costs.pdf)

## Overview

This project implements a complete portfolio construction and risk modelling framework in Python. It develops and evaluates mean–variance portfolios under realistic implementation constraints, including long-only restrictions, rolling-window backtesting, turnover measurement, and transaction cost modelling.

The objective is to assess whether theoretically optimal portfolios remain robust and economically viable out-of-sample when practical trading frictions are considered.

---

## Features

- Log return computation from historical price data  
- Estimation of expected returns and covariance matrices  
- Analytical Markowitz optimisation (minimum variance & tangency portfolios)  
- Long-only constrained optimisation using SLSQP  
- Efficient frontier construction  
- Rolling-window backtesting (1-year estimation, monthly rebalancing)  
- Weight drift modelling between rebalances  
- Turnover calculation and transaction cost modelling  
- Performance analytics (CAGR, volatility, Sharpe ratio, drawdowns)  
- Risk modelling:
  - Historical Value-at-Risk (VaR)
  - Gaussian (parametric) VaR
  - Historical Expected Shortfall (ES)

---

## Methodology

### Data
- 11 US equities
- Daily adjusted close prices
- Sample period: 2018–present
- Log returns used for estimation

### Portfolio Optimisation

Minimum variance portfolio:

min_w w'Σw  subject to  1'w = 1

Tangency (maximum Sharpe) portfolio:

w ∝ Σ⁻¹(μ − r_f 1)

Long-only constraints:

w_i ≥ 0  
Σ w_i = 1  

Efficient frontiers are constructed both analytically (unconstrained) and numerically (long-only).

---

### Rolling Backtest

- 252-day estimation window  
- Monthly rebalancing  
- Out-of-sample performance evaluation  
- Equal-weight benchmark comparison  

Weight drift between rebalances is modelled to compute realistic turnover.

---

### Transaction Costs

Turnover at each rebalance:

Turnover = 0.5 × Σ |w_new − w_drift|

Transaction cost model:

Cost = c × Turnover

where c = 15 basis points.

Net performance is compared against gross performance to evaluate economic viability.

---

### Risk Modelling

Daily portfolio returns are evaluated using:

- Historical VaR (95% and 99%)
- Gaussian VaR
- Historical Expected Shortfall

Results show that Gaussian VaR underestimates extreme tail risk relative to historical ES.

---

## Key Findings

- Unconstrained mean–variance optimisation produces extreme allocations.
- Long-only portfolios are more realistic but still exhibit substantial turnover.
- Maximum Sharpe portfolios incur significantly higher turnover than minimum variance portfolios.
- Transaction costs reduce the net Sharpe ratio of optimised portfolios.
- Equal-weight portfolios remain competitive out-of-sample.
- Gaussian VaR underestimates 99% tail risk relative to historical Expected Shortfall.

---

## Project Structure

data/  
  raw/  
  processed/  
outputs/  
  figures/  
  tables/  
src/  
  analytics.py  
  optimisation.py  
  optimisation_constrained.py  
  backtest.py  
  backtest_costs.py  
  performance.py  
  risk.py  
run_download_data.py  
run_statistics.py  
run_markowitz.py  
run_markowitz_longonly.py  
run_backtest.py  
run_backtest_costs.py  
run_risk_analysis.py  

---

## How to Run

Create and activate a virtual environment, then install dependencies:

pip install -r requirements.txt

Run the full pipeline:

python run_download_data.py  
python run_statistics.py  
python run_markowitz.py  
python run_markowitz_longonly.py  
python run_backtest.py  
python run_backtest_costs.py  
python run_risk_analysis.py  

Outputs are saved in the `outputs/figures/` and `outputs/tables/` directories.

---

## Technologies Used

- Python
- NumPy
- pandas
- matplotlib
- SciPy
- yfinance

---

## Extensions and Future Work

- Covariance shrinkage (Ledoit–Wolf)
- Regularised optimisation
- Turnover-constrained optimisation
- Regime-dependent portfolio construction
- Volatility targeting

---

## Summary

This project demonstrates a full portfolio construction and risk evaluation pipeline, highlighting the gap between theoretical optimisation and practical implementation under transaction costs and estimation error.

It combines optimisation theory, numerical methods, backtesting methodology, and risk analytics within a reproducible Python framework.