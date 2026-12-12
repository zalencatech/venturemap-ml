export const FAMILY_LABEL = {
  Ridge: "Ridge regression",
  RandomForestRegressor: "Random forest",
  GradientBoostingRegressor: "Gradient boosting",
};

export const familyName = (model) => FAMILY_LABEL[model] ?? model;

export function fmt(value, digits = 1) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

export const money = (value) => "$" + Math.round(value).toLocaleString("en-US");

// rows must be sorted best first; returns the best row of every model family
export function bestPerFamily(rows) {
  const seen = new Map();
  rows.forEach((row) => {
    if (!seen.has(row.model)) seen.set(row.model, row);
  });
  return [...seen.values()];
}

export function paramsText(params) {
  const entries = Object.entries(params ?? {});
  return entries.length ? entries.map(([k, v]) => `${k} = ${v === null ? "None" : v}`).join(", ") : "default settings";
}

export function groupBy(items, keyFn) {
  const map = new Map();
  items.forEach((item) => {
    const key = keyFn(item);
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(item);
  });
  return map;
}
