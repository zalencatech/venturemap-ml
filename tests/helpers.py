"""
SYNTHETIC data for the unit tests only - not real World Bank numbers.
It copies the shape of our dataset so the tests can run quickly and offline.
"""

import numpy as np
import pandas as pd


def make_synthetic_dataset(n_countries=12, first_year=2015, n_years=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_countries):
        base_income = float(rng.uniform(1500, 60000))
        for step in range(n_years):
            year = first_year + step
            gdp = base_income * (1 + 0.02 * step)
            internet = 15 * np.log10(gdp) + 3 * step - 10 + rng.normal(0, 2)
            rows.append({
                "country_code": f"C{i:02d}",
                "country_name": f"Testland {i}",
                "year": year,
                "gdp_growth_pct": float(rng.normal(3, 2)),
                "inflation_pct": float(rng.normal(5, 4)),
                "gdp_per_capita_usd": float(gdp),
                "internet_users_pct": float(np.clip(internet, 0, 100)),
            })
    df = pd.DataFrame(rows)
    # a few gaps, like the real data
    df.loc[3, "inflation_pct"] = np.nan
    df.loc[10, "gdp_growth_pct"] = np.nan
    df.loc[20, "internet_users_pct"] = np.nan
    return df
