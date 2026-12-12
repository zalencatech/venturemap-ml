import Reveal from "./Reveal.jsx";

// What happens to each column. The text documents the code in src/features.py.
const BRANCHES = {
  gdp_per_capita: {
    columns: "GDP per capita",
    steps: ["fill gaps with the median", "log1p (incomes span a huge range)", "scale to mean 0, spread 1"],
  },
  inflation: {
    columns: "Inflation",
    steps: ["fill gaps with the median", "arcsinh (like a log, but allows negatives; tames extreme values)", "scale to mean 0, spread 1"],
  },
  growth_and_year: {
    columns: "GDP growth, Year",
    steps: ["fill gaps with the median", "scale to mean 0, spread 1"],
  },
};

export default function PipelineSection({ results }) {
  const branches = results.checklist.one_pipeline.preprocessing_branches;
  const rows = results.dataset;

  return (
    <section id="pipeline" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">02 · The Pipeline</p>
          <h2>One object, from raw columns to a prediction</h2>
          <p className="section-lead">
            Everything that learns from data lives inside the Pipeline, so during cross-validation each step is fitted on the
            training folds only. That prevents the test data from leaking into the preprocessing.
          </p>
        </Reveal>

        <Reveal>
          <div className="panel pipe-diagram">
            <div className="pipe-col">
              <h3>Inputs</h3>
              <ul className="chips">
                {results.metadata.features.map((f) => <li key={f}>{results.metadata.feature_labels[f]}</li>)}
              </ul>
              <p className="muted">Target: {results.metadata.target}</p>
            </div>
            <div className="pipe-arrow" aria-hidden="true">→</div>
            <div className="pipe-col wide">
              <h3>preprocess (ColumnTransformer)</h3>
              {branches.map((name) => (
                <div key={name} className="branch">
                  <strong>{BRANCHES[name]?.columns ?? name}</strong>
                  <ol>{(BRANCHES[name]?.steps ?? []).map((s) => <li key={s}>{s}</li>)}</ol>
                </div>
              ))}
            </div>
            <div className="pipe-arrow" aria-hidden="true">→</div>
            <div className="pipe-col">
              <h3>model</h3>
              <p>One of three families, chosen by the grid search: ridge regression, random forest or gradient boosting.</p>
            </div>
          </div>
        </Reveal>

        <Reveal>
          <p className="chart-note">
            Missing values handled by the imputer: {Object.entries(rows.missing_feature_values).filter(([, n]) => n > 0)
              .map(([f, n]) => `${results.metadata.feature_labels[f]} (${n})`).join(", ") || "none"}.
            {" "}{rows.rows_dropped_no_target} rows had no internet-use value and were removed before training.
          </p>
        </Reveal>
      </div>
    </section>
  );
}
