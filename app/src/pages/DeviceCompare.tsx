import { Fragment, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useApi } from "../api";
import { base, Chart, lineOption, PALETTE, theme } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Loading, RunLink, Seg } from "../components/ui";
import { useDataset } from "../dataset";
import { fmtDuration, fmtNum } from "../fmt";

const devColor = (i: number) => PALETTE[i % PALETTE.length];

/** Two or more devices side by side: specs, measured peaks, and the same setup trained on each. */
export default function DeviceCompare() {
  const [params] = useSearchParams();
  const ids = params.get("ids") ?? "";
  const [ds] = useDataset();
  const { data, error } = useApi<any>(ids ? `/api/devices/compare?ids=${ids}${ds ? `&dataset=${encodeURIComponent(ds)}` : ""}` : null);
  if (!ids) return <div className="page"><Empty>Tick two or more devices on the <Link to="/devices">Devices</Link> page to compare them.</Empty></div>;
  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const devs: any[] = data.devices;
  if (devs.length < 2) return <div className="page"><Empty>Need at least two known devices to compare. <Link to="/devices">Back to Devices</Link></Empty></div>;
  const devIndex = Object.fromEntries(devs.map((d, i) => [d.id, i]));
  return (
    <div className="page">
      <div className="crumbs"><Link to="/devices">Devices</Link> / compare</div>
      <div className="page-head">
        <div>
          <h1>Compare {devs.length} devices</h1>
          <div className="sub">
            {devs.map((d, i) => (
              <span key={d.id} style={{ marginRight: 14 }}>
                <i style={{ display: "inline-block", width: 10, height: 10, borderRadius: 2, background: devColor(i), marginRight: 6, verticalAlign: "middle" }} />
                <Link to={`/devices/${d.id}`}>{d.id}</Link>
              </span>
            ))}
          </div>
        </div>
      </div>
      <Specs devs={devs} />
      <SameSetup groups={data.groups} total={data.total_groups ?? data.groups.length} devIndex={devIndex} ds={ds} />
    </div>
  );
}

function Specs({ devs }: { devs: any[] }) {
  const accs = [...new Set(devs.flatMap((d) => Object.keys(d.peaks ?? {})))];
  const best = (k: string, f: "gflops" | "gbps") => Math.max(...devs.map((d) => d.peaks?.[k]?.[f] ?? 0));
  const gpu = (d: any) => d.gpu?.name ? `${d.gpu.name}${d.gpu.cores ? ` (${d.gpu.cores} cores)` : ""}` : (d.gpus ?? []).join(", ") || "–";
  const rows: { label: string; cell: (d: any) => any }[] = [
    { label: "Chip", cell: (d) => d.chip ?? "–" },
    { label: "GPU", cell: (d) => <span className="muted">{gpu(d)}</span> },
    { label: "Memory", cell: (d) => (d.memory_gb != null ? `${d.memory_gb} GB` : "–") },
    { label: "CPU cores", cell: (d) => d.cpu?.cores ?? "–" },
    { label: "OS", cell: (d) => <span className="muted">{d.os ?? "–"}</span> },
    { label: "Runs · evals", cell: (d) => `${d.runs} · ${d.evals}` },
  ];
  const peakCell = (d: any, k: string, f: "gflops" | "gbps") => {
    const v = d.peaks?.[k]?.[f];
    if (v == null) return <span className="muted">–</span>;
    const b = best(k, f);
    return (
      <span className="mono">
        {fmtNum(v, 4)}
        {b > 0 && v < b && <span className="muted small"> ({fmtNum(v / b, 2)}×)</span>}
      </span>
    );
  };
  return (
    <div className="grid g2" style={{ marginBottom: 14 }}>
      <div className="panel flush">
        <h2>Specs and measured peaks</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th></th>
                {devs.map((d, i) => <th key={d.id} style={{ color: devColor(i) }}>{d.id}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.label}><td className="muted">{r.label}</td>{devs.map((d) => <td key={d.id}>{r.cell(d)}</td>)}</tr>
              ))}
              {accs.map((k) => (
                <Fragment key={k}>
                  <tr><td><span className="chip">{k}</span> GFLOP/s</td>{devs.map((d) => <td key={d.id}>{peakCell(d, k, "gflops")}</td>)}</tr>
                  <tr><td><span className="chip">{k}</span> GB/s</td>{devs.map((d) => <td key={d.id}>{peakCell(d, k, "gbps")}</td>)}</tr>
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
        {devs.some((d) => !d.peaks) && <div className="muted small" style={{ padding: "8px 16px" }}>A device without peaks has not been calibrated yet: run <code>sx device calibrate</code> on it.</div>}
        <div className="muted small" style={{ padding: "8px 16px 12px" }}>(0.5×) = half of the best device on that accelerator type.</div>
      </div>
      <div className="panel">
        <h2>Peak throughput</h2>
        <PeakBars devs={devs} field="gflops" title="GFLOP/s (matmul)" />
        <PeakBars devs={devs} field="gbps" title="GB/s (memory bandwidth)" />
      </div>
    </div>
  );
}

function PeakBars({ devs, field, title }: { devs: any[]; field: "gflops" | "gbps"; title: string }) {
  const option = useMemo(() => {
    const b = base();
    const t = theme();
    const accs = [...new Set(devs.flatMap((d) => Object.keys(d.peaks ?? {})))];
    return {
      ...b,
      title: { text: title, left: 0, top: 0, textStyle: { color: t.text2, fontSize: 12, fontWeight: 500 } },
      grid: { left: 8, right: 24, top: 28, bottom: 4, containLabel: true },
      tooltip: { ...(b.tooltip as any), trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: any) => (v == null ? "–" : fmtNum(v, 4)) },
      xAxis: { ...(b.xAxis as any), type: "value" },
      yAxis: { ...(b.yAxis as any), type: "category", data: accs },
      series: devs.map((d, i) => ({ name: d.id, type: "bar", data: accs.map((a) => d.peaks?.[a]?.[field] ?? null), itemStyle: { color: devColor(i) }, barMaxWidth: 16 })),
    } as any;
  }, [devs, field, title]);
  return <Chart option={option} height={60 + 16 * devs.length * Math.max(1, new Set(devs.flatMap((d) => Object.keys(d.peaks ?? {}))).size)} />;
}

/** Cumulative training time at each epoch, from time/epoch_s. */
function wallClock(epochs: [number, number][]): Map<number, number> {
  const m = new Map<number, number>();
  let t = 0;
  for (const [s, v] of [...epochs].sort((a, b) => a[0] - b[0])) {
    t += v;
    m.set(s, t);
  }
  return m;
}

function SameSetup({ groups, total, devIndex, ds }: { groups: any[]; total: number; devIndex: Record<string, number>; ds: string }) {
  const [gi, setGi] = useState(0);
  const [x, setX] = useState<"epoch" | "time">("epoch");
  const [curve, setCurve] = useState("");
  const [final, setFinal] = useState("");
  if (!groups.length)
    return (
      <div className="panel">
        <h2>Same setup on several devices</h2>
        <Empty>
          No finished runs{ds ? ` on ${ds}` : ""} trained the same configuration on more than one of these devices. Run a config you already have on the
          other machine (same hyperparameters, any seed) and it shows up here.
        </Empty>
      </div>
    );
  const g = groups[Math.min(gi, groups.length - 1)];
  const runs: any[] = g.runs;
  // one color per device, a lighter shade per accelerator so cpu vs cuda on one machine stay apart
  const combos = [...new Set(runs.map((r) => `${r.device} · ${r.accelerator ?? "?"}`))];
  const comboColor = (c: string) => {
    const dev = c.split(" · ")[0];
    const same = combos.filter((o) => o.startsWith(dev + " · "));
    const base = devColor(devIndex[dev] ?? 0);
    return same.indexOf(c) === 0 ? base : PALETTE[(Object.keys(devIndex).length + combos.indexOf(c)) % PALETTE.length];
  };
  const combo = (r: any) => `${r.device} · ${r.accelerator ?? "?"}`;
  const finalKeys = Object.keys(runs[0].last ?? {}).filter((k) => runs.every((r) => r.last?.[k] != null) && (k.startsWith("final/") || k.includes("score") || k.includes("acc")));
  const fKey = final && finalKeys.includes(final) ? final : finalKeys.includes("final/score") ? "final/score" : finalKeys[0] ?? "";
  const curveKeys = Object.keys(g.series).filter((k) => k !== "time/epoch_s").sort();
  const cKey = curve && curveKeys.includes(curve) ? curve : curveKeys.includes("val/score") ? "val/score" : curveKeys[0] ?? "";
  const clocks = Object.fromEntries(runs.map((r) => [r.id, wallClock(g.series["time/epoch_s"]?.[r.id] ?? [])]));
  const summary = combos.map((c) => {
    const rs = runs.filter((r) => combo(r) === c);
    const mean = (f: (r: any) => number | null) => {
      const xs = rs.map(f).filter((v): v is number => v != null && Number.isFinite(v));
      return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
    };
    const scores = rs.map((r) => r.last?.[fKey]).filter((v) => v != null);
    return { combo: c, n: rs.length, epoch: mean((r) => r.epoch_s_median), total: mean((r) => r.total_s), score: mean((r) => r.last?.[fKey] ?? null),
             lo: scores.length > 1 ? Math.min(...scores) : null, hi: scores.length > 1 ? Math.max(...scores) : null };
  });
  const fastest = Math.min(...summary.map((s) => s.epoch ?? Infinity));
  const pts = (r: any, k: string): [number, number][] => {
    const p = (g.series[k]?.[r.id] ?? []).map((q: any) => [q[0], q[1]] as [number, number]);
    if (x === "epoch") return p;
    const clk = clocks[r.id];
    return p.filter(([s]: [number, number]) => clk.has(s)).map(([s, v]: [number, number]) => [clk.get(s)!, v] as [number, number]);
  };
  const chart = (k: string) => {
    const o: any = lineOption(
      runs.map((r) => ({ name: `${r.id} · ${combo(r)}`, color: comboColor(combo(r)), points: pts(r, k) })),
      { xName: x === "epoch" ? "epoch" : "s" },
    );
    if (x === "time") o.xAxis = { ...o.xAxis, min: 0 };
    return o;
  };
  return (
    <div className="panel" style={{ marginBottom: 14 }}>
      <div className="row" style={{ justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
        <h2 style={{ margin: 0 }}>Same setup on several devices</h2>
        <div className="row">
          {groups.length > 1 && (
            <select value={gi} onChange={(e) => setGi(Number(e.target.value))}>
              {groups.map((o: any, i: number) => (
                <option key={i} value={i}>
                  {o.label} · {o.runs.map((r: any) => r.id).join(", ")}
                </option>
              ))}
            </select>
          )}
          <Seg options={[{ id: "epoch", label: "Per epoch" }, { id: "time", label: "Over training time" }]} value={x} onChange={setX} />
        </div>
      </div>
      <div className="muted small" style={{ margin: "6px 0 12px" }}>
        {total} setup{total === 1 ? "" : "s"} trained on more than one of these devices{ds ? ` (dataset ${ds})` : ""}. Runs count as the same setup when every
        hyperparameter they both record is equal; the seed may differ{g.seeds.length > 1 ? ` (here seeds ${g.seeds.join(", ")})` : ""}.
        {g.partial_keys.length > 0 && ` ${g.partial_keys.length} settings exist only on the newer runs and are assumed to be at their default on the older ones.`}
      </div>

      <div className="table-wrap" style={{ marginBottom: 14 }}>
        <table>
          <thead>
            <tr>
              <th>Device · accelerator</th>
              <th className="num">Runs</th>
              <th className="num">Median s / epoch</th>
              <th className="num">Relative speed</th>
              <th className="num">Total time</th>
              <th className="num">
                {finalKeys.length > 1 ? (
                  <select value={fKey} onChange={(e) => setFinal(e.target.value)} onClick={(e) => e.stopPropagation()}>
                    {finalKeys.map((k) => <option key={k}>{k}</option>)}
                  </select>
                ) : fKey || "Score"}
              </th>
            </tr>
          </thead>
          <tbody>
            {summary.map((s) => (
              <tr key={s.combo}>
                <td><i style={{ display: "inline-block", width: 10, height: 3, background: comboColor(s.combo), marginRight: 6, verticalAlign: "middle" }} /><strong>{s.combo}</strong></td>
                <td className="num">{s.n}</td>
                <td className="num">{fmtNum(s.epoch, 3)}</td>
                <td className="num">{s.epoch == null ? "–" : s.epoch === fastest ? <strong>fastest</strong> : `${fmtNum(s.epoch / fastest, 3)}× slower`}</td>
                <td className="num">{fmtDuration(s.total)}</td>
                <td className="num">{fmtNum(s.score, 4)}{s.lo != null && <span className="muted small"> ({fmtNum(s.lo, 4)}–{fmtNum(s.hi, 4)})</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="chart-grid" style={{ marginBottom: 14 }}>
        {g.series["time/epoch_s"] && (
          <div className="panel">
            <div className="chart-title"><span style={{ color: "var(--text)" }}>time/epoch_s</span></div>
            <Chart height={240} option={chart("time/epoch_s")} />
          </div>
        )}
        {cKey && (
          <div className="panel">
            <div className="chart-title">
              <select value={cKey} onChange={(e) => setCurve(e.target.value)}>
                {curveKeys.map((k) => <option key={k}>{k}</option>)}
              </select>
            </div>
            <Chart height={240} option={chart(cKey)} />
          </div>
        )}
      </div>

      <DataTable
        rows={runs}
        rowKey={(r: any) => r.id}
        cols={[
          { key: "id", label: "Run", render: (r: any) => <RunLink id={r.id} name={r.name} /> },
          { key: "dev", label: "Device", render: (r: any) => r.device },
          { key: "acc", label: "Accel.", render: (r: any) => <span className="chip">{r.accelerator ?? "?"}</span> },
          { key: "seed", label: "Seed", num: true, render: (r: any) => r.seed ?? "–" },
          { key: "ep", label: "Epochs", num: true, render: (r: any) => r.epochs },
          { key: "first", label: "1st epoch s", num: true, sort: (r: any) => r.epoch_s_first, render: (r: any) => fmtNum(r.epoch_s_first, 3) },
          { key: "med", label: "Median s / epoch", num: true, sort: (r: any) => r.epoch_s_median, render: (r: any) => fmtNum(r.epoch_s_median, 3) },
          { key: "tot", label: "Total", num: true, sort: (r: any) => r.total_s, render: (r: any) => fmtDuration(r.total_s) },
          { key: "score", label: fKey || "Score", num: true, sort: (r: any) => r.last?.[fKey], render: (r: any) => fmtNum(r.last?.[fKey], 4) },
        ]}
      />
      <details style={{ marginTop: 10 }}>
        <summary className="muted small" style={{ cursor: "pointer" }}>Shared configuration ({Object.keys(g.config).length} settings)</summary>
        <div className="mono small" style={{ marginTop: 6, columnWidth: 220 }}>
          {Object.entries(g.config).map(([k, v]) => <div key={k}><span className="muted">{k}</span> = {JSON.stringify(v)}</div>)}
        </div>
      </details>
    </div>
  );
}
