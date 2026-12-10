"""Shared fixtures."""

from __future__ import annotations

import pandas as pd
import pytest

from pyroml.config import CURATED_CSV
from pyroml.features import load_curated


@pytest.fixture(scope="session")
def curated() -> pd.DataFrame:
    if not CURATED_CSV.exists():
        pytest.skip("curated CSV not built; run `python -m pyroml.build_dataset`")
    return load_curated()
