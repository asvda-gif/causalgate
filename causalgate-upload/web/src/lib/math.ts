export interface FilterSpec {
  column: string;
  op: "==" | ">=" | "<=" | ">" | "<" | "!=";
  value: number;
}

export interface OlsResult {
  n: number;
  estimate: number;
  stdError: number;
  sign: "positive" | "negative" | "zero";
}

export interface FalsificationRow {
  x: string;
  y: string;
  z: string[];
  n: number;
  r: number;
  rawP: number;
  holmP: number;
  violated: boolean;
}

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

function invertMatrix(A: number[][]): number[][] | null {
  const n = A.length;
  const M = A.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let j = 0; j < 2 * n; j++) M[col][j] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let j = 0; j < 2 * n; j++) M[r][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row.slice(n));
}

function matchesFilter(val: number, f: FilterSpec): boolean {
  switch (f.op) {
    case "==": return val === f.value;
    case "!=": return val !== f.value;
    case ">=": return val >= f.value;
    case "<=": return val <= f.value;
    case ">": return val > f.value;
    case "<": return val < f.value;
  }
}

export function estimateOlsBrowser(
  csvData: Record<string, number[]> | null,
  treatment: string,
  outcome: string,
  controls: string[],
  filters: FilterSpec[] = []
): OlsResult | null {
  if (!csvData || !csvData[treatment] || !csvData[outcome]) return null;
  const total = csvData[treatment].length;
  const validControls = controls.filter(
    (c) => c !== treatment && c !== outcome && Boolean(csvData[c])
  );

  const idxs: number[] = [];
  for (let i = 0; i < total; i++) {
    let keep = true;
    for (const f of filters) {
      if (csvData[f.column] && !matchesFilter(csvData[f.column][i], f)) {
        keep = false;
        break;
      }
    }
    if (keep) idxs.push(i);
  }

  const n = idxs.length;
  const p = 2 + validControls.length; // intercept + treatment + controls
  if (n <= p + 2) return null;

  // Build X'X and X'y
  const XtX: number[][] = Array.from({ length: p }, () => Array(p).fill(0));
  const Xty: number[] = Array(p).fill(0);

  for (const idx of idxs) {
    const row = [1, csvData[treatment][idx], ...validControls.map((c) => csvData[c][idx])];
    const y = csvData[outcome][idx];
    for (let j = 0; j < p; j++) {
      Xty[j] += row[j] * y;
      for (let k = j; k < p; k++) {
        XtX[j][k] += row[j] * row[k];
      }
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
  }

  const beta = solveLinearSystem(XtX, Xty);
  const inv = invertMatrix(XtX);
  if (!beta || !inv) return null;

  let rss = 0;
  for (const idx of idxs) {
    const row = [1, csvData[treatment][idx], ...validControls.map((c) => csvData[c][idx])];
    let pred = 0;
    for (let j = 0; j < p; j++) pred += row[j] * beta[j];
    const err = csvData[outcome][idx] - pred;
    rss += err * err;
  }

  const sigma2 = rss / Math.max(1, n - p);
  const se = Math.sqrt(Math.max(0, sigma2 * inv[1][1]));
  const est = beta[1];

  return {
    n,
    estimate: Number(est.toFixed(3)),
    stdError: Number(se.toFixed(3)),
    sign: est > 0.001 ? "positive" : est < -0.001 ? "negative" : "zero",
  };
}

function residualize(y: number[], Z: number[][]): number[] {
  const n = y.length;
  if (Z.length === 0) {
    const mean = y.reduce((a, b) => a + b, 0) / n;
    return y.map((v) => v - mean);
  }
  const p = 1 + Z.length;
  const XtX: number[][] = Array.from({ length: p }, () => Array(p).fill(0));
  const Xty: number[] = Array(p).fill(0);
  for (let i = 0; i < n; i++) {
    const row = [1, ...Z.map((col) => col[i])];
    for (let j = 0; j < p; j++) {
      Xty[j] += row[j] * y[i];
      for (let k = j; k < p; k++) XtX[j][k] += row[j] * row[k];
    }
  }
  for (let j = 0; j < p; j++) {
    for (let k = 0; k < j; k++) XtX[j][k] = XtX[k][j];
  }
  const beta = solveLinearSystem(XtX, Xty);
  if (!beta) return y;
  return y.map((val, i) => {
    let pred = beta[0];
    for (let j = 0; j < Z.length; j++) pred += beta[j + 1] * Z[j][i];
    return val - pred;
  });
}

// Abramowitz & Stegun erfc approximation for two-sided normal p-value
function normalTwoSidedP(z: number): number {
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const poly =
    t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return Math.max(0, Math.min(1, poly * Math.exp(-x * x)));
}

export function runHolmFalsificationBrowser(
  csvData: Record<string, number[]> | null,
  claims: Array<{ x: string; y: string; z: string[] }>,
  alpha = 0.01,
  minEffect = 0.08
): FalsificationRow[] {
  if (!csvData) return [];
  const rows: FalsificationRow[] = [];

  for (const c of claims) {
    if (!csvData[c.x] || !csvData[c.y] || c.z.some((zv) => !csvData[zv])) continue;
    const xArr = csvData[c.x];
    const yArr = csvData[c.y];
    const zCols = c.z.map((zv) => csvData[zv]);
    const n = xArr.length;

    const rx = residualize(xArr, zCols);
    const ry = residualize(yArr, zCols);

    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < n; i++) {
      sxy += rx[i] * ry[i];
      sxx += rx[i] * rx[i];
      syy += ry[i] * ry[i];
    }
    const r = sxx > 1e-12 && syy > 1e-12 ? sxy / Math.sqrt(sxx * syy) : 0;
    const clipped = Math.max(-0.999999, Math.min(0.999999, r));
    const dof = Math.max(1, n - c.z.length - 3);
    const zStat = Math.atanh(clipped) * Math.sqrt(dof);
    const rawP = normalTwoSidedP(zStat);

    rows.push({
      x: c.x,
      y: c.y,
      z: c.z,
      n,
      r: Number(r.toFixed(4)),
      rawP,
      holmP: rawP,
      violated: false,
    });
  }

  // Holm-Bonferroni step-down correction
  const m = rows.length;
  const order = rows.map((_, i) => i).sort((a, b) => rows[a].rawP - rows[b].rawP);
  let runningMax = 0;
  order.forEach((idx, rank) => {
    const adj = Math.min(1, (m - rank) * rows[idx].rawP);
    runningMax = Math.max(runningMax, adj);
    rows[idx].holmP = runningMax;
    rows[idx].violated = runningMax < alpha && Math.abs(rows[idx].r) >= minEffect;
  });

  return rows;
}