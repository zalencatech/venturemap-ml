"""Settings shared by every module of the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input: the cleaned dataset produced by our VentureMap ETL pipeline (World Bank data).
DATA_PATH = PROJECT_ROOT / "data" / "venturemap_clean.csv"

# Outputs
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "venturemap_model.joblib"
MODEL_INFO_PATH = MODEL_DIR / "model_info.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.json"
WEB_RESULTS_PATH = PROJECT_ROOT / "frontend" / "public" / "data" / "ml_results.json"

# What we predict and what we predict it from
TARGET = "internet_users_pct"
FEATURES = ["gdp_per_capita_usd", "gdp_growth_pct", "inflation_pct", "year"]
GROUP_COLUMN = "country_code"                      # rows of one country always stay together
ID_COLUMNS = ["country_code", "country_name", "year"]

FEATURE_LABELS = {
    "gdp_per_capita_usd": "GDP per capita (US$)",
    "gdp_growth_pct": "GDP growth (%)",
    "inflation_pct": "Inflation (%)",
    "year": "Year",
}

# Evaluation settings
TEST_SIZE = 0.2        # share of countries held out for the final test
RANDOM_STATE = 42      # fixed seed so every run gives the same split and the same model
CV_FOLDS = 5           # cross-validation folds inside the training countries
