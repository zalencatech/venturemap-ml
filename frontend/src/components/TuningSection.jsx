import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { GRID, PALETTE, TICK, TOOLTIP } from "../theme.js";
import { bestPerFamily, familyName, fmt, paramsText } from "../utils.js";
import Reveal from "./Reveal.jsx";

export default function TuningSection({ results }) {
  const rows = results.search_results;
  const families = bestPerFamily(rows);
  const [family, setFamily] = useState("all");
  const shown = (family === "all" ? rows : rows.filter((r) => r.model === family)).slice(0, 12);

  const chartData = families.map((row) => ({ name: familyName(row.model), cv_mae: row.cv_mae, model: row.model }));
  const cv = results.checklist.cv_search;

  return (
    <section id="tuning" className="section">
      <div className="container">
        <Reveal>
          <p className="kicker">03 · Hyperparameter search</p>
          <h2>{cv.candidates} candidates, {cv.total_fits} cross-validated fits</h2>
          <p className="section-lead">
            Every candidate is scored with {cv.folds}-fold cross-validation inside the training countries
            ({cv.cv}), so each validation fold is made of countries the model has not seen. The candidate with the lowest
            mean absolute error wins. The test countries are not touched here.
          </p>
        </Reveal>

        <div className="grid-2">
          <Reveal>
            <div className="panel chart-card">
              <h3>Best cross-validated error per model family</h3>
              <p className="chart-sub">Mean absolute error in percentage points of internet use (lower is better)</p>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={chartData} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }}>
                  <CartesianGrid horizontal={false} stroke={GRID} />
                  <XAxis type="number" tick={TICK} domain={[0, (max) => Math.ceil(max + 1)]} allowDecimals={false} />
                  <YAxis type="category" dataKey="name" width={130} tick={TICK} />
                  <Tooltip {...TOOLTIP} formatter={(v) => `${fmt(v, 2)} pts`} cursor={{ fill: "rgba(255,255,255,0.06)" }} />
                  <Bar dataKey="cv_mae" name="CV MAE" radius={[0, 4, 4, 0]}>
                    {chartData.map((d, i) => <Cell key={d.model} fill={d.model === rows[0].model ? PALETTE[0] : PALETTE[4]} fillOpacity={d.model === rows[0].model ? 1 : 0.55} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="chart-note">Winner: {familyName(rows[0].model)} ({paramsText(rows[0].params)}).</p>
            </div>
          </Reveal>

          <Reveal delay={100}>
            <div className="panel chart-card">
              <div className="chart-head">
                <h3>Top candidates</h3>
                <select value={family} onChange={(e) => setFamily(e.target.value)} aria-label="Model family">
                  <option value="all">All families</option>
                  {families.map((f) => <option key={f.model} value={f.model}>{familyName(f.model)}</option>)}
                </select>
              </div>
              <div className="table-wrap">
                <table className="compact">
                  <thead><tr><th>#</th><th>Model</th><th>Settings</th><th className="num">CV MAE</th><th className="num">CV R²</th></tr></thead>
                  <tbody>
                    {shown.map((row) => (
                      <tr key={row.rank + paramsText(row.params) + row.model}>
                        <td>{row.rank}</td>
                        <td>{familyName(row.model)}</td>
                        <td className="wrap">{paramsText(row.params)}</td>
                        <td className="num">{fmt(row.cv_mae, 2)} ± {fmt(row.cv_mae_std, 2)}</td>
                        <td className="num">{fmt(row.cv_r2, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </Reveal>
        </div>
      </div>
    </section>
  );
}
