import { paramsText, familyName } from "../utils.js";
import Reveal from "./Reveal.jsx";

// Four requirements of the assignment, each with the evidence found in the results file.
export default function Checklist({ results }) {
  const c = results.checklist;
  const reload = c.joblib_reload;

  const items = [
    {
      title: "One Pipeline (preprocessing + model)",
      ok: c.one_pipeline.steps.length >= 2,
      lines: [
        `Steps: ${c.one_pipeline.steps.join(" → ")}`,
        `Preprocessing branches: ${c.one_pipeline.preprocessing_branches.join(", ")}`,
        `Final model: ${familyName(c.one_pipeline.final_model)}`,
      ],
    },
    {
      title: "Cross-validated hyperparameter search",
      ok: c.cv_search.total_fits > 0,
      lines: [
        `${c.cv_search.candidates} candidates × ${c.cv_search.folds} folds = ${c.cv_search.total_fits} fits`,
        `Folds: ${c.cv_search.cv}`,
        `Best: ${paramsText(c.cv_search.best_params)}`,
      ],
    },
    {
      title: "Score on a held-out test set",
      ok: c.held_out_test.n_rows > 0,
      lines: [
        `${c.held_out_test.n_rows} rows from ${c.held_out_test.countries.length} countries the model never saw`,
        `Countries: ${c.held_out_test.countries.join(", ")}`,
        `Test MAE: ${c.held_out_test.mae} percentage points`,
      ],
    },
    {
      title: "Saved model reloads (joblib)",
      ok: reload.identical_predictions,
      lines: [
        `Saved file: ${reload.file_size_kb} KB`,
        `Reloaded model vs original on ${reload.rows_checked} rows`,
        reload.identical_predictions
          ? `Identical predictions (largest difference ${reload.max_abs_difference})`
          : `Predictions differ (largest difference ${reload.max_abs_difference})`,
      ],
    },
  ];

  return (
    <section id="checklist" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">01 · Requirements</p>
          <h2>The checklist, with evidence</h2>
          <p className="section-lead">Each box is ticked by the code itself while the project runs; the details below come from the saved results file.</p>
        </Reveal>
        <div className="grid-2">
          {items.map((item, i) => (
            <Reveal key={item.title} delay={i * 80}>
              <div className="panel check-card">
                <div className="check-head">
                  <span className={`tick${item.ok ? " ok" : " bad"}`} aria-label={item.ok ? "done" : "failed"}>{item.ok ? "✓" : "✕"}</span>
                  <h3>{item.title}</h3>
                </div>
                <ul>{item.lines.map((line) => <li key={line}>{line}</li>)}</ul>
              </div>
            </Reveal>
          ))}
        </div>
      </div>
    </section>
  );
}
