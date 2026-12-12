import { useMemo, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { useApi } from "../api";
import { base, Chart, PALETTE, theme } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Level, LEVEL_TEXT, Loading, Seg, Tabs, Info } from "../components/ui";
import DatasetRuns from "../components/DatasetRuns";
import Knowledge from "../components/Knowledge";
import Proposals from "../components/Proposals";
import { fmtNum, shortParams } from "../fmt";

export default function BenchmarkDetail() {
  const { id } = useParams();
  const [trials, setTrials] = useState(false);
  const { data, error } = useApi<any>(`/api/benchmarks/${id}${trials ? "?trials=1" : ""}`, 8000);
  const nav = useNavigate();
  const [axis, setAxis] = useState<"latency" | "energy">("latency");
  const [sp] = useSearchParams();
  const [tab, setTab] = useState<"knowledge" | "proposals" | "runs" | "leaderboard">((sp.get("tab") as any) || "knowledge");
  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const b = data.benchmark;
  const devices = Object.keys(data.pareto);

  return (
    <div className="page">
      <div className="crumbs"><Link to="/benchmarks">Datasets</Link> / {b.id}</div>
      <div className="page-head">
        <div>
          <h1>{b.id}</h1>
          <div className="sub">
            <span className="mono">{b.metric}</span> ({b.mode}) · L2 requires ≥ {b.min_seeds} seeds on one platform and a second platform whose mean lies within that
            platform's 95% CI + ε = {b.epsilon}
            {b.dataset && <> · data <span className="mono">{b.dataset}</span></>}
          </div>
        </div>
        <label className="row small muted">
          <input type="checkbox" checked={trials} onChange={(e) => setTrials(e.target.checked)} /> include one-off sweep trials
        </label>
      </div>

      <Tabs tabs={[{ id: "knowledge", label: "Knowledge" }, { id: "proposals", label: "Proposals" }, { id: "runs", label: "All runs" }, { id: "leaderboard", label: "Leaderboard & devices" }]} value={tab} onChange={setTab} />
      {tab === "knowledge" && <Knowledge dataset={b.id} />}
      {tab === "proposals" && <Proposals dataset={b.id} initialBase={sp.get("base") ?? undefined} />}
      {tab === "runs" && <DatasetRuns dataset={b.id} />}
      {tab === "leaderboard" && <>
      <div className="panel flush" style={{ marginBottom: 14 }}>
        <h2>Leaderboard</h2>
        <DataTable
          rows={data.groups}
          rowKey={(g: any) => g.group}
          onRowClick={(g: any) => nav(g.runs.length > 1 ? `/compare?runs=${g.runs.slice(0, 10).join(",")}` : `/runs/${g.runs[0]}`)}
          empty={<Empty>No finished runs on this benchmark yet.</Empty>}
          cols={[
            { key: "rank", label: "#", num: true, render: (g: any) => data.groups.indexOf(g) + 1 },
            {
              key: "name",
              label: "Experiment",
              render: (g: any) => (
                <div>
                  <strong>{g.name}</strong> <span className="muted small">{g.kinds.join(", ")}</span>
                  <div className="muted small mono">{shortParams(g.config ?? {}, 6)}</div>
                </div>
              ),
            },
            { key: "mean", label: <>Mean<Info k="mean" /></>, num: true, sort: (g: any) => g.mean, render: (g: any) => <strong>{fmtNum(g.mean)}</strong> },
            { key: "std", label: <>± std<Info k="std" /></>, num: true, render: (g: any) => fmtNum(g.std, 2) },
            { key: "ci", label: <>95% CI<Info k="ci" /></>, num: true, render: (g: any) => (g.ci != null ? `± ${fmtNum(g.ci, 2)}` : "–") },
            { key: "n", label: <>n<Info k="n" /></>, num: true, sort: (g: any) => g.n, render: (g: any) => g.n },
            {
              key: "plat",
              label: "Platforms",
              render: (g: any) => (
                <div className="row" style={{ gap: 4 }}>
                  {Object.entries(g.platforms).map(([p, s]: any) => (
                    <span key={p} className="chip" title={`${fmtNum(s.mean)} ± ${fmtNum(s.std, 2)}`}>
                      {p.split(":")[1]} ×{s.n}
                      {p in (g.agreement ?? {}) ? (g.agreement[p] ? " ✓" : " ✗") : ""}
                    </span>
                  ))}
                </div>
              ),
            },
            { key: "level", label: <>Level<Info k="level" /></>, sort: (g: any) => g.level, render: (g: any) => <Level l={g.level} title={LEVEL_TEXT[g.level]} /> },
            { key: "todo", label: "To reach the next level", render: (g: any) => <span className="muted small">{g.todo?.[0] ?? (g.level === "L2" ? "verified" : "")}</span> },
          ]}
        />
      </div>

      <div className="panel">
        <div className="panel-head">
          <h2>Quality vs. {axis === "latency" ? "speed" : "energy"} per device</h2>
          <Seg options={[{ id: "latency", label: "Latency" }, { id: "energy", label: "Energy" }]} value={axis} onChange={setAxis} />
        </div>
        {devices.length === 0 ? (
          <Empty>
            No evaluations yet. Measure trained models with <code>sx.evaluate(model, example_input, quality=fn, runtime="torch"|"onnxruntime")</code>.
          </Empty>
        ) : (
          <div className="chart-grid">
            {devices.map((d) => (
              <div key={d}>
                <div className="chart-title">{d}<span>Pareto front highlighted</span></div>
                <Pareto points={data.pareto[d]} mode={b.mode} metric={b.metric} axis={axis} />
              </div>
            ))}
          </div>
        )}
      </div>
      </>}
    </div>
  );
}

function paretoFront(pts: any[], cost: (p: any) => number, mode: string): Set<any> {
  const better = (a: number, b: number) => (mode === "max" ? a >= b : a <= b);
  const strictly = (a: number, b: number) => (mode === "max" ? a > b : a < b);
  return new Set(
    pts.filter(
      (p) => !pts.some((o) => o !== p && better(o.quality, p.quality) && cost(o) <= cost(p) && (strictly(o.quality, p.quality) || cost(o) < cost(p))),
    ),
  );
}

function Pareto({ points: all, mode, metric, axis }: { points: any[]; mode: string; metric: string; axis: "latency" | "energy" }) {
  const nav = useNavigate();
  const cost = (p: any) => (axis === "latency" ? p.latency_ms : p.energy_j * 1000);
  const points = all.filter((p) => cost(p) != null && Number.isFinite(cost(p)) && cost(p) > 0);
  const option = useMemo(() => {
    const b = base();
    const t = theme();
    const front = paretoFront(points, cost, mode);
    const groups: Record<string, any[]> = {};
    for (const p of points) (groups[`${p.runtime}/${p.accelerator}`] ??= []).push(p);
    const line = [...front].sort((a, b) => cost(a) - cost(b));
    return {
      ...b,
      legend: { top: 0, textStyle: { color: t.text2, fontSize: 11 } },
      grid: { left: 8, right: 16, top: 30, bottom: 8, containLabel: true },
      tooltip: {
        ...(b.tooltip as any),
        trigger: "item",
        formatter: (p: any) => {
          const d = p.data.p;
          if (!d) return "";
          return `<b>${d.run}</b> ${d.runtime}/${d.accelerator}<br/>${metric}: ${fmtNum(d.quality)}<br/>p50 latency: ${fmtNum(d.latency_ms, 3)} ms${d.energy_j != null ? `<br/>energy: ${fmtNum(d.energy_j * 1000, 3)} mJ / inference` : ""}${d.memory_mb ? `<br/>peak mem: ${fmtNum(d.memory_mb, 3)} MB` : ""}${d.params ? `<br/>params: ${d.params.toLocaleString()}` : ""}`;
        },
      },
      xAxis: { ...(b.xAxis as any), type: "log", name: axis === "latency" ? "latency p50 (ms, log)" : "energy per inference (mJ, log)", nameLocation: "middle", nameGap: 24, splitLine: { show: true, lineStyle: { color: t.border, type: "dashed" } } },
      yAxis: { ...(b.yAxis as any), name: `${metric} ${mode === "max" ? "↑" : "↓"}` },
      series: [
        ...Object.entries(groups).map(([k, pts], i) => ({
          name: k, type: "scatter", symbolSize: (_v: any, p: any) => (front.has(p.data.p) ? 12 : 8),
          itemStyle: { color: PALETTE[i % PALETTE.length], opacity: 0.85 },
          data: pts.map((p) => ({ value: [cost(p), p.quality], p })),
        })),
        { name: "Pareto front", type: "line", step: mode === "max" ? "start" : "end", data: line.map((p) => [cost(p), p.quality]), showSymbol: false, lineStyle: { color: t.text3, type: "dashed", width: 1 }, silent: true, z: 0 },
      ],
    } as any;
  }, [points, mode, metric, axis]);
  if (!points.length) {
    return <Empty>{axis === "energy" ? <>No energy measurements yet. Set up a power backend once (<code>brew install macmon</code>), then <code>sx device power</code> to check.</> : "No latency measurements."}</Empty>;
  }
  return <Chart option={option} height={300} onClick={(p: any) => p?.data?.p?.run && nav(`/runs/${p.data.p.run}`)} />;
}
