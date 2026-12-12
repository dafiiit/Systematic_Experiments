/** How a metric is still changing: the derivative of a training curve, in "improvement" terms. */

/** "down" if lower is better (losses, errors), "up" if higher is better (scores, accuracy); null if unknown. */
export function direction(key: string): "up" | "down" | null {
  const k = key.toLowerCase();
  if (/(loss|mse|mae|err|rmse|nll|ppl|perplex|time|_s$)/.test(k)) return k.includes("time") ? null : "down";
  if (/(score|acc|f1|auc|iou|psnr|map|reward|precision|recall)/.test(k)) return "up";
  return null;
}

/** Least-squares slope of y over x. */
function slope(pts: [number, number][]): number | null {
  const n = pts.length;
  if (n < 2) return null;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (const [x, y] of pts) { sx += x; sy += y; sxx += x * x; sxy += x * y; }
  const d = n * sxx - sx * sx;
  return d ? (n * sxy - sx * sy) / d : null;
}

/**
 * Improvement rate along the run: for each point, the trailing-window slope, as % change of
 * the value per 10 % of the run's length, signed so that > 0 means "getting better"
 * (for metrics of unknown direction, > 0 means increasing).
 */
export function improvementRate(points: [number, number][], key: string, windowFrac = 0.1): [number, number][] {
  const pts = points.filter((p) => Number.isFinite(p[1]));
  if (pts.length < 4) return [];
  const span = pts[pts.length - 1][0] - pts[0][0] || 1;
  const w = Math.max(3, Math.round(pts.length * windowFrac));
  const sign = direction(key) === "down" ? -1 : 1;
  const out: [number, number][] = [];
  for (let i = w - 1; i < pts.length; i++) {
    const win = pts.slice(i - w + 1, i + 1);
    const s = slope(win);
    const mean = win.reduce((a, p) => a + p[1], 0) / win.length;
    if (s == null || !mean) continue;
    out.push([pts[i][0], (100 * sign * s * span * 0.1) / Math.abs(mean)]);
  }
  return out;
}

export type Trend = { rate: number; label: string; tone: "good" | "flat" | "bad" | "neutral" } | null;

/** Summary over the last 25 % of the curve: is training on likely to help? */
export function trend(points: [number, number][], key: string): Trend {
  const pts = points.filter((p) => Number.isFinite(p[1]));
  if (pts.length < 8) return null;
  const tail = pts.slice(Math.floor(pts.length * 0.75));
  const s = slope(tail);
  const span = pts[pts.length - 1][0] - pts[0][0] || 1;
  const mean = tail.reduce((a, p) => a + p[1], 0) / tail.length;
  if (s == null || !mean) return null;
  const dir = direction(key);
  const rate = (100 * (dir === "down" ? -1 : 1) * s * span * 0.1) / Math.abs(mean);
  const pct = `${rate > 0 ? "+" : ""}${rate.toFixed(rate >= 10 || rate <= -10 ? 0 : 1)} %`;
  if (!dir) return { rate, label: `${pct} per 10 % of run (last quarter)`, tone: "neutral" };
  if (rate > 0.5) return { rate, label: `still improving: ${pct} per 10 % more steps`, tone: "good" };
  if (rate < -0.5) return { rate, label: `getting worse: ${pct} per 10 % more steps`, tone: "bad" };
  return { rate, label: `flat (${pct} per 10 % more steps)`, tone: "flat" };
}

export const TONE_COLOR = { good: "#2f9e5b", flat: "#9a9a92", bad: "#d64545", neutral: "#9a9a92" };
