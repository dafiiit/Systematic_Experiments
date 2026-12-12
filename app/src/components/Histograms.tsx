import { useMemo, useState } from "react";
import { useApi } from "../api";
import { fmtNum } from "../fmt";
import { Empty, Info, Loading, Seg } from "./ui";

type Slice = { x: number; lo: number; hi: number; counts: number[] };
const KINDS = ["weights", "biases", "activations", "gradients", "other"] as const;
type Kind = (typeof KINDS)[number];
const kindOf = (tag: string): Kind => (KINDS as readonly string[]).includes(tag.split("/").pop()!) ? (tag.split("/").pop() as Kind) : "other";

/** Ridgeline ("offset") histogram like TensorBoard: one curve per recorded step, early at the back. */
function Ridge({ slices, mode }: { slices: Slice[]; mode: "offset" | "overlay" }) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 330, H = 190, pad = { l: 8, r: 44, t: 10, b: 22 };
  const lo = Math.min(...slices.map((s) => s.lo)), hi = Math.max(...slices.map((s) => s.hi));
  const n = slices.length;
  const depth = mode === "offset" ? Math.min(110, H - pad.t - pad.b - 40) : 0;
  const ridgeH = H - pad.t - pad.b - depth;
  const xs = (v: number) => pad.l + ((v - lo) / (hi - lo || 1)) * (W - pad.l - pad.r);
  const density = slices.map((s) => {
    const bw = (s.hi - s.lo) / s.counts.length || 1;
    const tot = s.counts.reduce((a, b) => a + b, 0) || 1;
    return s.counts.map((c) => c / tot / bw);
  });
  const maxD = Math.max(...density.flat(), 1e-12);
  const paths = slices.map((s, i) => {
    const base = pad.t + ridgeH + (mode === "offset" ? (n > 1 ? (depth * i) / (n - 1) : 0) : 0);
    const bw = (s.hi - s.lo) / s.counts.length;
    const pts = density[i].map((d, j) => [xs(s.lo + (j + 0.5) * bw), base - (d / maxD) * ridgeH] as [number, number]);
    const line = `M${xs(s.lo)},${base} ` + pts.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") + ` L${xs(s.hi)},${base}`;
    return { line, base, i };
  });
  const color = (i: number) => {
    const t = n > 1 ? i / (n - 1) : 1; // 0 = first step (light), 1 = last (dark)
    return `hsl(22, ${55 + 30 * t}%, ${78 - 32 * t}%)`;
  };
  const yTicks = n > 1 ? [0, Math.floor((n - 1) / 2), n - 1] : [0];
  return (
    <svg width={W} height={H} style={{ display: "block" }} onMouseLeave={() => setHover(null)}>
      {paths.map(({ line, i }) => (
        <path key={i} d={line} fill={mode === "offset" ? color(i) : "none"} fillOpacity={mode === "offset" ? 0.9 : 0}
          stroke={hover === i ? "var(--text)" : mode === "offset" ? "rgba(255,255,255,0.55)" : color(i)} strokeWidth={hover === i ? 1.6 : mode === "offset" ? 0.5 : 1.2}
          onMouseEnter={() => setHover(i)} />
      ))}
      {mode === "offset" && yTicks.map((i) => (
        <text key={i} x={W - pad.r + 4} y={paths[i].base} fontSize={9.5} fill="currentColor" opacity={0.55} dominantBaseline="middle">{fmtNum(slices[i].x, 3)}</text>
      ))}
      <text x={pad.l} y={H - 6} fontSize={9.5} fill="currentColor" opacity={0.55}>{fmtNum(lo, 2)}</text>
      <text x={W - pad.r} y={H - 6} fontSize={9.5} fill="currentColor" opacity={0.55} textAnchor="end">{fmtNum(hi, 2)}</text>
      {lo < 0 && hi > 0 && <line x1={xs(0)} x2={xs(0)} y1={pad.t} y2={H - pad.b} stroke="currentColor" strokeOpacity={0.18} strokeDasharray="2 3" />}
      {hover != null && (
        <text x={pad.l + 2} y={pad.t + 8} fontSize={10.5} fill="currentColor">step {fmtNum(slices[hover].x, 4)} · range {fmtNum(slices[hover].lo, 3)} … {fmtNum(slices[hover].hi, 3)}</text>
      )}
    </svg>
  );
}

/** Distributions of weights / biases / activations / gradients per layer over training. */
export default function Histograms({ runId, live }: { runId: string; live: boolean }) {
  const { data } = useApi<any>(`/api/runs/${runId}/histograms`, live ? 10000 : false);
  const [kind, setKind] = useState<Kind | "all">("weights");
  const [mode, setMode] = useState<"offset" | "overlay">("offset");
  const [filter, setFilter] = useState("");
  const tags = useMemo(() => Object.keys(data?.tags ?? {}), [data]);
  if (!data) return <Loading />;
  if (!tags.length) return <Empty>No histograms recorded. They are written by <code>sx.watch(model)</code> (weights, biases, activations, gradients per layer) and <code>sx.log_histogram(tag, values, step)</code> / TensorBoard's <code>add_histogram</code>.</Empty>;
  const kinds = KINDS.filter((k) => tags.some((t) => kindOf(t) === k));
  const shown = tags.filter((t) => (kind === "all" || kindOf(t) === kind) && t.toLowerCase().includes(filter.toLowerCase()));
  return (
    <div className="stack">
      <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
        <Seg options={[...kinds.map((k) => ({ id: k, label: k })), { id: "all" as const, label: "all" }]} value={kind} onChange={setKind} />
        {kind !== "all" && kind !== "other" && <Info k={kind} />}
        <Seg options={[{ id: "offset", label: "Offset" }, { id: "overlay", label: "Overlay" }]} value={mode} onChange={setMode} />
        <Info k="histograms" />
        <input className="search" placeholder="Filter layers…" value={filter} onChange={(e) => setFilter(e.target.value)} style={{ width: 180 }} />
        <span className="muted small">{shown.length} of {tags.length} · early steps light (back), late steps dark (front)</span>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 12 }}>
        {shown.map((t) => (
          <div key={t} className="panel" style={{ padding: "8px 10px" }}>
            <div className="chart-title"><span style={{ color: "var(--text)" }}>{t}</span><span>{data.tags[t].length} steps</span></div>
            <Ridge slices={data.tags[t]} mode={mode} />
          </div>
        ))}
      </div>
    </div>
  );
}
