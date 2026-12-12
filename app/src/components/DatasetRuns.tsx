import { useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useApi } from "../api";
import { fmtDuration, fmtNum } from "../fmt";
import { base, Chart, lineOption, PALETTE, theme } from "./Chart";
import { DataTable, Empty, Loading, RunLink, Seg } from "./ui";

const fmtV = (v: any) => (v == null ? "–" : typeof v === "number" ? fmtNum(v, 4) : String(v));

/** All finished runs of a dataset in one view: curves, value vs any config key, and a ranked table. */
export default function DatasetRuns({ dataset }: { dataset: string }) {
  const [metric, setMetric] = useState("");
  const [curve, setCurve] = useState("");
  const [topN, setTopN] = useState<"10" | "25" | "all">("25");
  const [param, setParam] = useState("");
  const [sel, setSel] = useState<Set<string>>(new Set());
  const nav = useNavigate();
  const qs = new URLSearchParams();
  if (metric) qs.set("metric", metric);
  if (curve) qs.set("curve", curve);
  const { data } = useApi<any>(`/api/datasets/${encodeURIComponent(dataset)}/runs?${qs}`);

  const ranked = useMemo(() => {
    if (!data) return [];
    const sign = data.mode === "max" ? -1 : 1;
    return [...data.runs].filter((r: any) => r.value != null).sort((a: any, b: any) => sign * (a.value - b.value));
  }, [data]);
  const best = ranked[0];
  const pkey = param || data?.varying?.find((k: string) => k === "epochs") || data?.varying?.[0] || "";

  const scatter = useMemo(() => {
    if (!data || !pkey) return null;
    const b = base();
    const t = theme();
    const vals = ranked.map((r: any) => r.config[pkey]);
    const numeric = vals.every((v: any) => v == null || typeof v === "number");
    const cats = numeric ? [] : [...new Set(vals.map((v: any) => fmtV(v)))].sort();
    return {
      ...b,
      grid: { left: 8, right: 16, top: 16, bottom: 8, containLabel: true },
      tooltip: { ...(b.tooltip as any), trigger: "item", formatter: (p: any) => `<b>${p.data.id}</b><br/>${pkey}: ${fmtV(p.data.raw)}<br/>${data.metric}: ${fmtNum(p.data.value[1])}` },
      xAxis: numeric ? { ...(b.xAxis as any), type: "value", name: pkey, nameLocation: "middle", nameGap: 24, scale: true } : { ...(b.xAxis as any), type: "category", data: cats, name: pkey, nameLocation: "middle", nameGap: 24 },
      yAxis: { ...(b.yAxis as any), type: "value", scale: true, name: data.metric },
      series: [{
        type: "scatter", symbolSize: 7, itemStyle: { color: PALETTE[0], opacity: 0.75 },
        data: ranked.filter((r: any) => r.config[pkey] != null || !numeric).map((r: any) => ({ id: r.id, raw: r.config[pkey], value: [numeric ? r.config[pkey] : fmtV(r.config[pkey]), r.value] })),
        markLine: best ? { silent: true, symbol: "none", lineStyle: { color: t.text3, type: "dashed" }, data: [{ yAxis: best.value }] } : undefined,
      }],
    } as any;
  }, [data, ranked, pkey, best]);

  if (!data) return <Loading />;
  if (!data.runs.length) return <Empty>No finished runs on {dataset} yet.</Empty>;
  const shown = topN === "all" ? ranked : ranked.slice(0, Number(topN));
  const curveSeries = shown.filter((r: any) => r.curve?.length).map((r: any, i: number) => ({
    name: r.id, points: r.curve.map((p: any) => [p[0], p[1]]) as [number, number][],
    color: i < 10 ? PALETTE[i % PALETTE.length] : theme().text3, width: i < 3 ? 2.2 : 1, opacity: i < 10 ? 0.95 : 0.35,
  }));
  const diffFromBest = (r: any) => !best || r.id === best.id ? "best" :
    data.varying.filter((k: string) => JSON.stringify(r.config[k]) !== JSON.stringify(best.config[k])).slice(0, 6)
      .map((k: string) => `${k}=${fmtV(r.config[k])}`).join(" · ");
  const toggle = (id: string) => setSel((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });

  return (
    <div className="stack">
      <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
        <label className="row small muted">Ranked by
          <select value={data.metric} onChange={(e) => { setMetric(e.target.value); setCurve(""); }}>
            {data.metrics.map((k: string) => <option key={k}>{k}</option>)}
          </select>
          <span className="mono">({data.mode})</span>
        </label>
        <label className="row small muted">Curves of
          <select value={data.curve} onChange={(e) => setCurve(e.target.value)}>
            {data.metrics.map((k: string) => <option key={k}>{k}</option>)}
          </select>
        </label>
        <Seg options={[{ id: "10", label: "Top 10" }, { id: "25", label: "Top 25" }, { id: "all", label: "All" }]} value={topN} onChange={setTopN} />
        <span className="muted small">{ranked.length} finished runs with a value · best {best && <RunLink id={best.id} />} {best && fmtNum(best.value)}</span>
        <button className="primary" disabled={sel.size < 2} onClick={() => nav(`/compare?runs=${[...sel].join(",")}`)}>Compare {sel.size > 0 ? `(${sel.size})` : "selected"}</button>
        <button onClick={() => nav(`/compare?runs=${ranked.slice(0, 8).map((r: any) => r.id).join(",")}`)}>Compare top 8</button>
      </div>
      <div className="grid g2">
        <div className="panel">
          <div className="chart-title">{data.curve} over training<span>top 10 in color, best 3 bold</span></div>
          {curveSeries.length ? <Chart height={300} option={lineOption(curveSeries, { xName: "step" })} onClick={(p: any) => p?.seriesName && nav(`/runs/${p.seriesName}`)} />
            : <Empty>No curve logged for {data.curve}.</Empty>}
        </div>
        <div className="panel">
          <div className="chart-title">
            {data.metric} by
            <select value={pkey} onChange={(e) => setParam(e.target.value)} style={{ marginLeft: 6 }}>
              {data.varying.map((k: string) => <option key={k}>{k}</option>)}
            </select>
            <span>each dot a run; dashed: best</span>
          </div>
          {scatter && <Chart height={300} option={scatter} onClick={(p: any) => p?.data?.id && nav(`/runs/${p.data.id}`)} />}
        </div>
      </div>
      <div className="panel flush">
        <DataTable
          rows={ranked}
          rowKey={(r: any) => r.id}
          selected={sel}
          onRowClick={(r: any) => nav(`/runs/${r.id}`)}
          cols={[
            { key: "sel", label: "", render: (r: any) => <input type="checkbox" checked={sel.has(r.id)} onClick={(e) => e.stopPropagation()} onChange={() => toggle(r.id)} /> },
            { key: "rank", label: "#", num: true, render: (r: any) => ranked.indexOf(r) + 1 },
            { key: "id", label: "Run", render: (r: any) => <RunLink id={r.id} name={r.name} /> },
            { key: "value", label: data.metric, num: true, sort: (r: any) => r.value, render: (r: any) => <strong>{fmtNum(r.value)}</strong> },
            { key: "sweep", label: "Sweep", render: (r: any) => <span className="muted mono small">{r.sweep ?? "–"}</span> },
            { key: pkey, label: pkey, sort: (r: any) => r.config[pkey], render: (r: any) => <span className="mono">{fmtV(r.config[pkey])}</span> },
            { key: "dur", label: "Duration", num: true, sort: (r: any) => r.duration, render: (r: any) => fmtDuration(r.duration) },
            { key: "diff", label: "Differs from best", render: (r: any) => <span className="muted small mono">{diffFromBest(r)}</span> },
          ]}
        />
      </div>
    </div>
  );
}
