import numpy as np
from scipy.optimize import minimize

def portfolio_return(w: np.ndarray, mu: np.ndarray) -> float:
    return float(w @ mu)

def portfolio_var(w: np.ndarray, sigma: np.ndarray) -> float:
    return float(w @ sigma @ w)

def portfolio_vol(w: np.ndarray, sigma: np.ndarray) -> float:
    return float(np.sqrt(portfolio_var(w, sigma)))

def long_only_min_variance(sigma: np.ndarray) -> np.ndarray:
    """
    Minimise w' Σ w subject to:
      sum(w) = 1
      w_i >= 0
    """
    n = sigma.shape[0]
    w0 = np.ones(n) / n

    bounds = [(0.0, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    res = minimize(
        fun=lambda w: portfolio_var(w, sigma),
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(f"Min variance optimisation failed: {res.message}")

    return res.x

def long_only_max_sharpe(mu: np.ndarray, sigma: np.ndarray, rf: float) -> np.ndarray:
    """
    Maximise Sharpe ratio subject to:
      sum(w) = 1
      w_i >= 0

    Equivalent to minimising negative Sharpe:
      - (w' mu - rf) / sqrt(w' Σ w)
    """
    n = len(mu)
    w0 = np.ones(n) / n

    bounds = [(0.0, 1.0)] * n
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def neg_sharpe(w):
        ret = portfolio_return(w, mu)
        vol = portfolio_vol(w, sigma)
        # guard against divide by zero
        if vol <= 1e-12:
            return 1e6
        return - (ret - rf) / vol

    res = minimize(
        fun=neg_sharpe,
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 2000, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(f"Max Sharpe optimisation failed: {res.message}")

    return res.x

def long_only_efficient_frontier(mu: np.ndarray, sigma: np.ndarray, targets: np.ndarray):
    """
    For each target return R:
      min w' Σ w
      s.t. sum(w)=1, w>=0, w' mu = R

    Returns:
      W: (K,N) weights
      vols: (K,)
      rets: (K,)
      success_mask: (K,) boolean (True if solved)
    """
    n = len(mu)
    bounds = [(0.0, 1.0)] * n
    w0 = np.ones(n) / n

    W = []
    vols = []
    rets = []
    success = []

    for R in targets:
        cons = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, R=R: float(w @ mu) - float(R)},
        ]

        res = minimize(
            fun=lambda w: portfolio_var(w, sigma),
            x0=w0,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 5000, "ftol": 1e-12},
        )

        if res.success:
            w = res.x
            W.append(w)
            rets.append(float(w @ mu))
            vols.append(float(np.sqrt(w @ sigma @ w)))
            success.append(True)
            w0 = w  # warm start helps speed/stability
        else:
            # still append placeholders for alignment
            W.append(np.full(n, np.nan))
            rets.append(np.nan)
            vols.append(np.nan)
            success.append(False)

    return np.array(W), np.array(vols), np.array(rets), np.array(success, dtype=bool)