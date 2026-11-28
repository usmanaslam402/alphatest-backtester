"""Price data helpers: synthetic series for demos and CSV loading."""
import csv

import numpy as np


def gbm(n: int = 2520, mu: float = 0.08, sigma: float = 0.2, s0: float = 100.0,
        seed: int = 7, periods_per_year: int = 252) -> np.ndarray:
    """Geometric Brownian motion path with a fixed seed."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / periods_per_year
    steps = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n - 1)
    return s0 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))


def load_csv(path: str, column: str = "close") -> np.ndarray:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or column not in rows[0]:
        raise ValueError(f"column '{column}' not found in {path}")
    return np.array([float(r[column]) for r in rows])
