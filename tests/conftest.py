import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The pipeline scripts live in Code/ as standalone modules, not a package.
CODE_DIR = Path(__file__).resolve().parent.parent / "Code"
sys.path.insert(0, str(CODE_DIR))


def make_demand(days: int, start: str = "2025-01-06", noise: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Synthetic half-hourly demand with a daily and weekly shape, in the
    same column layout the pipeline reads (datetime, ND)."""
    dt = pd.date_range(start, periods=days * 48, freq="30min")
    hour = dt.hour + dt.minute / 60
    daily = 5000 * np.sin(2 * np.pi * (hour - 6) / 24)
    weekly = np.where(dt.dayofweek >= 5, -3000, 0)
    nd = 25000 + daily + weekly
    if noise:
        nd = nd + np.random.default_rng(seed).normal(0, noise, len(dt))
    return pd.DataFrame({"datetime": dt, "ND": nd})


@pytest.fixture
def demand_factory():
    return make_demand
