import pandas as pd 
import numpy as np 
from typing import Optional, Dict, Any, Tuple
import scipy.stats as st




def historical_var(returns: pd.Series, alpha: float = 0.05) -> float:

    r = returns.dropna().values
    if len(r) == 0:
        return 0.0
    return float(-np.percentile(r, 100.0 * alpha))


def parametric_var(returns: pd.Series, alpha: float = 0.05) -> float:

    r = returns.dropna()
    if r.empty:
        return 0.0
    mu = r.mean()
    sigma = r.std(ddof=1)
    z = st.norm.ppf(alpha)
    return float(-(mu + z * sigma))


def expected_shortfall(returns: pd.Series, alpha: float = 0.05) -> float:

    r = returns.dropna()
    if r.empty:
        return 0.0
    cutoff = r.quantile(alpha)
    tail = r[r <= cutoff]
    if tail.empty:
        return float(-cutoff)
    return float(-tail.mean())