export function fmtNum(v: any, digits = 4): string {
  if (v === null || v === undefined || v === "") return "–";
  if (typeof v !== "number") return String(v);
  if (!Number.isFinite(v)) return String(v);
  if (Number.isInteger(v) && Math.abs(v) < 1e6) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-4 || a >= 1e6)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toString();
}

export function fmtPct(v: any): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "–";
  return `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
}

export function fmtAgo(ts?: number | null): string {
  if (!ts) return "–";
  const d = Date.now() / 1000 - ts;
  if (d < 60) return `${Math.max(0, Math.floor(d))}s ago`;
  if (d < 3600) return `${Math.floor(d / 60)}m ago`;
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`;
  return `${Math.floor(d / 86400)}d ago`;
}

export function fmtDate(ts?: number | null): string {
  if (!ts) return "–";
  return new Date(ts * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

export function fmtDuration(s?: number | null): string {
  if (s === null || s === undefined || !Number.isFinite(s)) return "–";
  if (s < 60) return `${s.toFixed(1)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`;
}

export function fmtBytes(b?: number | null): string {
  if (!b) return "0 B";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let v = b;
  while (v >= 1024 && i < u.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${u[i]}`;
}

export function runDuration(r: { created?: number; ended?: number | null; status?: string }): number | null {
  if (!r.created) return null;
  const end = r.ended ?? (r.status === "running" ? Date.now() / 1000 : null);
  return end ? end - r.created : null;
}

export function shortParams(p: Record<string, any>, max = 4): string {
  return Object.entries(p)
    .slice(0, max)
    .map(([k, v]) => `${k.split(".").pop()}=${fmtNum(v, 3)}`)
    .join("  ");
}
