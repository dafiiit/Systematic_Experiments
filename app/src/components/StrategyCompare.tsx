import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { post, useApi } from "../api";
import { base, Chart, PALETTE, theme } from "./Chart";
import { DataTable, Loading } from "./ui";
import { fmtNum, fmtPct } from "../fmt";

/** Best-so-far curves of all sweeps in a group (one per proposer), on a shared x axis of experiments run. */
export default function StrategyCompare({ group }: { group: string }) {
  const { data } = useApi<any>(`/api/sweep-compare?group=${encodeURIComponent(group)}`, 5000);
  const nav = useNavigate();
  const sweeps = (data?.sweeps ?? []).filter((s: any) => s.strategy && !s.name?.endsWith("/init"));
  const option = useMemo(() => {
    if (!sweeps.length) return null;
    const b = base();
    const t = theme();
    const shared = Math.max(...sweeps.map((s: any) => s.shared));
    const series: any[] = [];
    sweeps.forEach((s: any, i: number) => {
      const color = PALETTE[i % PALETTE.length];
      series.push({
        name: s.strategy, type: "line", step: "end", showSymbol: false, lineStyle: { width: 2.2, color }, itemStyle: { color },
        data: s.curve.filter((p: any) => p.best != null).map((p: any) => [p.n, p.best]),
      });
      series.push({
        name: s.strategy, type: "scatter", symbolSize: 6, itemStyle: { color, opacity: 0.45 },
        data: s.curve.filter((p: any) => !p.shared && p.objective != null).map((p: any) => ({ value: [p.n, p.objective], id: p.id })),
        tooltip: { formatter: (p: any) => `${s.strategy} · ${p.data.id}<br/>score ${fmtNum(p.value[1], 4)}` },
      });
    });
    if (shared) {
      series.push({
        name: "shared init", type: "line", data: [], silent: true,
        markArea: { itemStyle: { color: t.border, opacity: 0.35 }, label: { show: true, color: t.text3, fontSize: 11, position: "insideTop" },
          data: [[{ name: "shared start", xAxis: 0.5 }, { xAxis: shared + 0.5 }]] },
      });
    }
    const all = sweeps.flatMap((s: any) => s.curve.map((p: any) => p.objective)).filter((v: any) => v != null) as number[];
    const top = Math.max(...all);
    const lo = all.length ? [...all].sort((a, c) => a - c)[Math.floor(all.length * 0.2)] : undefined;
    return {
      ...b,
      legend: { top: 0, data: sweeps.map((s: any) => s.strategy), textStyle: { color: t.text2, fontSize: 11 } },
      grid: { left: 8, right: 16, top: 30, bottom: 4, containLabel: true },
      tooltip: { ...(b.tooltip as any), trigger: "item" },
      xAxis: { ...(b.xAxis as any), type: "value", name: "experiments run", nameLocation: "end", min: 0, minInterval: 1 },
      yAxis: { ...(b.yAxis as any), type: "value", name: `best ${sweeps[0].metric}`, min: lo != null ? Math.floor(lo) : undefined, max: Math.ceil(top * 1.02) },
      series,
    } as any;
  }, [data]);
  if (!data) return <Loading />;
  if (!sweeps.length) return null;
  return (
    <div className="panel" style={{ marginBottom: 14 }}>
      <div className="panel-head">
        <h2>Which method finds good experiments fastest · <span className="mono">{group}</span></h2>
        <div className="row">
          <span className="muted small">line: best so far · dots: each experiment</span>
          <JobControl name={group} />
        </div>
      </div>
      <div className="grid g2">
        <Chart option={option!} height={300} onClick={(p: any) => p?.data?.id && nav(`/runs/${p.data.id}`)} />
        <div>
          <DataTable
            rows={sweeps}
            rowKey={(s: any) => s.id}
            onRowClick={(s: any) => nav(`/sweeps/${s.id}`)}
            initialSort={{ key: "best", dir: -1 }}
            cols={[
              { key: "strategy", label: "Method", render: (s: any) => <span className="chip">{s.strategy}</span> },
              { key: "trials", label: "Own trials", num: true, sort: (s: any) => s.trials, render: (s: any) => s.trials },
              { key: "best", label: "Best", num: true, sort: (s: any) => s.best, render: (s: any) => <b>{fmtNum(s.best, 4)}</b> },
              { key: "mae", label: "Prediction error", num: true, sort: (s: any) => s.calibration?.mae, render: (s: any) => (s.calibration ? fmtNum(s.calibration.mae, 3) : "–") },
              { key: "cov", label: "Inside ±1σ", num: true, sort: (s: any) => s.calibration?.coverage_1sd, render: (s: any) => (s.calibration ? fmtPct(s.calibration.coverage_1sd) : "–") },
            ]}
          />
          <div className="muted small" style={{ marginTop: 8 }}>
            All methods start from the same shared initial experiments and take turns. Prediction error compares what a model-based method
            expected an experiment to score with what it actually scored; a calibrated method has ≈ 68 % inside its ±1σ band.
          </div>
        </div>
      </div>
    </div>
  );
}

/** Stop / continue the background job (e.g. an experiment loop) that feeds this group. */
export function JobControl({ name }: { name: string }) {
  const { data, reload } = useApi<any>("/api/jobs", 3000);
  const [busy, setBusy] = useState(false);
  const job = data?.jobs?.find((j: any) => j.name === name);
  if (!job) return null;
  const act = async (what: "stop" | "start") => {
    setBusy(true);
    try {
      await post(`/api/jobs/${encodeURIComponent(name)}/${what}`, {});
      setTimeout(reload, 800);
    } finally {
      setTimeout(() => setBusy(false), 1500);
    }
  };
  const running = job.status === "running";
  const stopping = job.status === "stopping";
  return (
    <div className="row">
      <span className="chip" style={{ background: running ? "#2f6fde" : stopping ? "#c99a06" : undefined, color: running || stopping ? "white" : undefined }}>
        {job.complete && !running ? "complete" : job.status}
      </span>
      {running && <button disabled={busy} onClick={() => act("stop")}>■ Stop</button>}
      {stopping && <button disabled>Stopping…</button>}
      {!running && !stopping && !job.complete && <button className="primary" disabled={busy} onClick={() => act("start")}>▶ Continue</button>}
    </div>
  );
}
