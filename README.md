# VentureMap ML — scikit-learn Pipeline

Programming for AI · Project 2

We build one scikit-learn `Pipeline` (preprocessing + model), tune it with cross-validated hyperparameter search,
score it on countries it has never seen, save it with `joblib` and show the results in a web app.

## Problem

Can a country's economic indicators predict the share of its population that uses the internet?

- **Target:** `internet_users_pct` (individuals using the internet, % of population)
- **Inputs:** GDP per capita (US$), GDP growth (%), inflation (%), year
- **Data:** World Bank World Development Indicators for 25 countries, 2015–2024, collected by our Project 1
  ETL pipeline (VentureMap) and stored in `data/venturemap_clean.csv`. 250 rows; 3 rows have no internet-use value and
  are removed, which leaves 247 rows.

## Assignment checklist

| Requirement | Where it is done |
|---|---|
| One Pipeline (preprocessing + model) | `src/features.py`, `src/model.py` |
| Cross-validated hyperparameter search | `src/train.py` (`GridSearchCV` with `GroupKFold`) |
| Score on a held-out test set | `src/data.py` (split), `src/evaluate.py`, `main.py` |
| Saved model reloads (joblib) | `src/persistence.py`, test in `tests/test_persistence.py` |

## How the project works

1. **Split by country.** 20 countries are used for training and tuning, 5 are held out for the final test
   (`GroupShuffleSplit`, seed 42). Whole countries are held out because neighbouring years of one country look alike;
   a random row split would let the model see the test countries during training and give a flattering score.
2. **Pipeline.** `preprocess` (a `ColumnTransformer`) followed by `model`.
   - GDP per capita: median imputation → `log1p` → standard scaling
   - Inflation: median imputation → `arcsinh` (a log-like transform that accepts negative values and tames extreme ones) → scaling
   - GDP growth and year: median imputation → scaling
3. **Search.** The grid covers three model families (ridge regression, random forest, gradient boosting): 31 candidates,
   each scored with 5-fold `GroupKFold` cross-validation inside the training countries (155 fits). Selection uses mean
   absolute error.
4. **Test.** The winning pipeline is scored once on the held-out countries and compared with a baseline that always
   predicts the training average.
5. **Save and reload.** The fitted pipeline is written to `models/venturemap_model.joblib`, loaded again and checked
   to give identical predictions.
6. **Extra checks for the website:** permutation importance, a leave-one-country-out check over all 25 countries, and a grid
   of model predictions for the what-if explorer.

## Results (from our run)

| | MAE (points) | RMSE (points) | R² |
|---|---|---|---|
| Final model on 5 test countries (gradient boosting) | 13.2 | 17.1 | 0.53 |
| Baseline (training average) on the same countries | 24.4 | 29.5 | −0.41 |
| Leave-one-country-out, all 25 countries | 7.1 | 9.6 | 0.84 |

Cross-validated MAE of the best candidate of each family: gradient boosting 6.44, random forest 6.55, ridge 8.23.
Best settings: `learning_rate=0.05, max_depth=2, n_estimators=100`.

What we observed:

- The model beats the baseline on the test countries, but the test error (13.2) is about twice the cross-validation error
  (6.4). Viet Nam (25.3 points) and Egypt (18.4) are predicted badly: their internet use is much higher than their GDP per
  capita suggests. With only 5 test countries, a single hard case moves the score a lot, which is why we also report the
  leave-one-country-out result. We kept the seed fixed and did not try other seeds to get a better test score.
- GDP per capita is by far the most important input (shuffling it raises the test error by about 13 points; year about 2).
  GDP growth and inflation add practically nothing.

## Limitations

- Small dataset (247 usable rows, 25 countries); results change with which countries are held out.
- The model finds associations. It does not show that income causes internet adoption.
- Year is an input and tree models do not extrapolate, so this is not a forecast of future years.
- Results describe these countries and years only.
- `models/venturemap_model.joblib` was saved with scikit-learn 1.9.1 and numpy 2.5. Loading it with a very different
  scikit-learn version can fail or warn; run `python main.py` to create a fresh file for your own environment.

## Project structure

```
README.md
main.py                      runs the whole project
pytest.ini
data/venturemap_clean.csv    input dataset (from Project 1)
src/
  config.py                  paths, column names, seeds
  data.py                    loading, dropping missing targets, split by country
  features.py                preprocessing (ColumnTransformer)
  model.py                   the Pipeline and the hyperparameter grid
  train.py                   GridSearchCV and the search table
  evaluate.py                metrics, baseline, importance, leave-one-country-out, what-if grid
  persistence.py             joblib save, load and reload check
  export_results.py          writes the JSON file used by the website
tests/                       pytest tests (synthetic data only)
models/                      saved model and a small info file
reports/metrics.json         short summary of the results
frontend/                    React + Vite website
  public/data/ml_results.json   results read by the website
```

## Running it

Python 3.10 or newer. We developed and tested with Python 3.13 and scikit-learn 1.9.

```bash
pip install pandas scikit-learn joblib pytest
python main.py        # trains, evaluates, saves the model and writes the results (about 20 seconds)
python -m pytest -q   # 37 tests
```

The website:

```bash
cd frontend
npm install
npm run dev           # development server
npm run build         # production build
```

`python main.py` writes `frontend/public/data/ml_results.json`; the website only displays numbers from that file.
If the file does not exist the site shows a message instead of any numbers.

## Deployment (Vercel)

Import the repository in Vercel, set **Root Directory** to `frontend` (framework preset: Vite, build command
`npm run build`, output directory `dist`). Vercel only builds the website and uses the committed
`ml_results.json`; it does not run Python.

## Team

| Member | Roll number | Part |
|---|---|---|
| Azwer Ullah Khan | 2025-AI-94 | Web app, deployment, README |
| Adan Qasir Abbas | 2025-AI-192 | Data: configuration, loading, country split, data tests |
| M. Haris | 2025-AI-228 | Pipeline: preprocessing, model, grid search, tests |
| Zainab Irshad | 2025-AI-76 | Evaluation, joblib persistence, results export, `main.py`, tests |
