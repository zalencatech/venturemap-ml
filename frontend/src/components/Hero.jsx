import Counter from "./Counter.jsx";

const NODES = [
  ["Dataset", "World Bank indicators"],
  ["Split", "by country"],
  ["Preprocess", "impute · log · scale"],
  ["Model", "ridge · forest · boosting"],
  ["Grid search", "cross-validated"],
  ["Test", "unseen countries"],
  ["joblib", "save & reload"],
];

export default function Hero({ results }) {
  const final = results?.final_model;
  return (
    <section id="top" className="hero">
      <div className="container">
        <p className="eyebrow">Programming for AI · Project 2</p>
        <h1 className="hero-title">scikit-learn<br /><span>ML Pipeline</span></h1>
        <p className="hero-text">
          Can a country's economy predict how many of its people are online? One Pipeline
          takes World Bank indicators from raw numbers to a tuned, tested and saved model.
        </p>

        {final && (
          <ul className="hero-stats">
            <li>
              <strong><Counter value={final.test.mae} digits={1} /> pts</strong>
              <span>test error (MAE) on unseen countries</span>
            </li>
            <li>
              <strong><Counter value={final.baseline_test.mae} digits={1} /> pts</strong>
              <span>error of the "always the average" baseline</span>
            </li>
            <li>
              <strong><Counter value={results.leave_one_country_out.metrics.r2} digits={2} /></strong>
              <span>R² when each of the 25 countries is predicted by a model that never saw it</span>
            </li>
          </ul>
        )}

        <ol className="flow" aria-label="The steps of the project">
          {NODES.map(([title, note], i) => (
            <li key={title} style={{ "--i": i }}>
              <span className="flow-dot" aria-hidden="true">{i + 1}</span>
              <strong>{title}</strong>
              <small>{note}</small>
            </li>
          ))}
        </ol>
      </div>
      <a href="#checklist" className="scroll-hint" aria-label="Scroll to the checklist"><span>Scroll</span><i /></a>
    </section>
  );
}
