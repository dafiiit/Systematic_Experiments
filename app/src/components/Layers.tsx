import { useMemo, useState } from "react";
import { useApi } from "../api";
import { base, Chart, lineOption, PALETTE, theme } from "./Chart";
import { DataTable, Empty, Info, Loading, Seg } from "./ui";
import { fmtNum, fmtPct } from "../fmt";

export const SUGGESTION_COLORS: Record<string, string> = { shrink: "#4C78A8", grow: "#F58518", ok: "#54A24B", output: "#9a9a92" };

type Dyn = "update_ratio" | "g_ratio" | "dead_frac" | "eff_width";
const DYN: { id: Dyn; label: string; log: boolean; hint: string }[] = [
  { id: "update_ratio", label: "Update / weight", log: true, hint: "How much each step changes a layer, relative to its weights. Healthy ≈ 1e-3; ≫ 1e-2 is unstable, ≪ 1e-4 barely learns." },
  { id: "g_ratio", label: "Gradient / weight", log: true, hint: "Gradient norm relative to weight norm. Layers far below the others are starved of gradient." },
  { id: "dead_frac", label: "Dead units", log: false, hint: "Share of units whose output never varies (measured on what the next layer receives)." },
  { id: "eff_width", label: "Effective width", log: false, hint: "Participation ratio of the activations: roughly how many independent directions a layer uses." },
];

export function Suggestion({ s }: { s: string }) {
  return <span className="chip" style={{ background: SUGGESTION_COLORS[s] ?? undefined, color: "white" }}>{s}</span>;
}

export default function Layers({ runId, live }: { runId: string; live: boolean }) {
  const { data } = useApi<any>(`/api/runs/${runId}/layers`, live ? 5000 : false);
  const [dyn, setDyn] = useState<Dyn>("update_ratio");
  if (!data) return <Loading />;
  const rep = data.report;
  const hidden = rep ? rep.layers.filter((l: any) => !l.output_layer) : [];
  return (
    <div className="stack">
      {rep ? (
        <>
          <div className="grid g2">
            <div className="panel">
              <div className="panel-head">
                <h2>Who does the heavy lifting</h2>
                <span className="muted small">importance vs. cost per hidden layer</span>
              </div>
              <Shares layers={hidden} />
            </div>
            <div className="panel">
              <div className="panel-head">
                <h2>How concentrated is each layer</h2>
                <span className="muted small">units sorted by importance</span>
              </div>
              <Concentration layers={hidden} />
            </div>
          </div>
          <div className="panel flush">
            <h2>Per-layer diagnosis</h2>
            <div className="muted small" style={{ padding: "2px 16px 8px" }}>
              Measured on {rep.samples} validation samples after training. <b>Remove x %</b>: loss when the x % least important units are
              deleted (×1.00 = free). <b>Re-init</b>: loss when the layer is reset to its initial weights (≈ ×1 → it learned little).
            </div>
            <DataTable
              rows={rep.layers}
              rowKey={(l: any) => l.name}
              cols={[
                { key: "name", label: "Layer", render: (l: any) => <div style={{ whiteSpace: "nowrap" }}><span className="mono">{l.name}</span><div className="muted small">{l.type} {l.shape.join("×")}</div></div> },
                { key: "width", label: "Units", num: true, sort: (l: any) => l.width, render: (l: any) => l.width },
                { key: "params", label: "Params", num: true, sort: (l: any) => l.params, render: (l: any) => fmtNum(l.params, 3) },
                { key: "imp", label: <>Importance<Info k="importance" /></>, num: true, sort: (l: any) => l.importance, render: (l: any) => (l.importance == null ? "–" : fmtPct(l.importance)) },
                { key: "k90", label: "Units for 90 %", num: true, sort: (l: any) => l.imp_k90, render: (l: any) => (l.imp_k90 == null || l.output_layer ? "–" : `${l.imp_k90} / ${l.width}`) },
                { key: "eff", label: <>Eff. width<Info k="eff_width" /></>, num: true, sort: (l: any) => l.eff_width, render: (l: any) => fmtNum(l.eff_width, 3) },
                { key: "dead", label: <>Dead<Info k="dead_frac" /></>, num: true, sort: (l: any) => l.dead_frac, render: (l: any) => fmtPct(l.dead_frac) },
                { key: "reinit", label: "Re-init", num: true, sort: (l: any) => l.reinit_loss_ratio, render: (l: any) => ratio(l.reinit_loss_ratio) },
                ...[0.25, 0.5, 0.75].map((f) => ({
                  key: `p${f}`, label: `Remove ${f * 100} %`, num: true,
                  sort: (l: any) => l.prune_curve.find((p: any) => p.frac === f)?.loss_ratio,
                  render: (l: any) => ratio(l.prune_curve.find((p: any) => p.frac === f)?.loss_ratio),
                })),
                {
                  key: "sug", label: "Suggestion", sort: (l: any) => l.suggestion,
                  render: (l: any) => (
                    <div style={{ minWidth: 240, maxWidth: 360 }}>
                      <Suggestion s={l.suggestion} />{" "}
                      {l.suggestion !== "ok" && l.suggestion !== "output" && <span className="mono">{l.width} → {l.suggested_width}</span>}
                      <div className="muted small">{l.reasons?.[0]}</div>
                    </div>
                  ),
                },
              ]}
            />
          </div>
        </>
      ) : (
        <Empty>No layer report yet. Call <code>sx.analyze_layers(model, val_batches, loss_fn)</code> after training.</Empty>
      )}
      <div className="panel">
        <div className="panel-head">
          <h2>Training dynamics per layer</h2>
          <Seg options={DYN.map((d) => ({ id: d.id, label: d.label }))} value={dyn} onChange={setDyn} /><Info k={dyn} />
        </div>
        <div className="muted small" style={{ marginBottom: 8 }}>{DYN.find((d) => d.id === dyn)!.hint}</div>
        {data.series.length ? <Dynamics data={data} metric={dyn} /> : <Empty>No training dynamics recorded. Add <code>sx.watch(model)</code> before the training loop.</Empty>}
      </div>
    </div>
  );
}

function ratio(v: number | null | undefined) {
  if (v == null) return "–";
  const t = theme();
  const color = v <= 1.02 ? "#54A24B" : v >= 1.5 ? "#E45756" : t.text;
  return <span style={{ color }}>×{v >= 100 ? v.toFixed(0) : v.toFixed(2)}</span>;
}

function Shares({ layers }: { layers: any[] }) {
  const option = useMemo(() => {
    const b = base();
    const t = theme();
    const names = layers.map((l) => l.name).reverse();
    const row = (key: string) => layers.map((l) => +(100 * (l[key] ?? 0)).toFixed(1)).reverse();
    const pshare = layers.reduce((a, l) => a + l.params, 0) || 1;
    const fshare = layers.reduce((a, l) => a + l.flops, 0) || 1;
    return {
      ...b,
      legend: { top: 0, textStyle: { color: t.text2, fontSize: 11 } },
      grid: { left: 8, right: 24, top: 28, bottom: 4, containLabel: true },
      tooltip: { ...(b.tooltip as any), trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: any) => `${v} %` },
      xAxis: { ...(b.xAxis as any), type: "value", max: 100, axisLabel: { color: t.text3, formatter: "{value} %" }, splitLine: { show: true, lineStyle: { color: t.border, type: "dashed" } } },
      yAxis: { ...(b.yAxis as any), type: "category", data: names, axisLabel: { color: t.text2, fontFamily: t.mono, fontSize: 11 } },
      series: [
        { name: "importance", type: "bar", data: row("importance"), itemStyle: { color: PALETTE[1] }, barGap: "10%" },
        { name: "params", type: "bar", data: layers.map((l) => +((100 * l.params) / pshare).toFixed(1)).reverse(), itemStyle: { color: PALETTE[0] } },
        { name: "FLOPs", type: "bar", data: layers.map((l) => +((100 * l.flops) / fshare).toFixed(1)).reverse(), itemStyle: { color: PALETTE[4] } },
      ],
    } as any;
  }, [layers]);
  return <Chart option={option} height={Math.max(200, 40 + layers.length * 46)} />;
}

function Concentration({ layers }: { layers: any[] }) {
  const option = useMemo(() => {
    const series = layers
      .filter((l) => l.unit_importance?.length)
      .map((l, i) => {
        const v = [...l.unit_importance].sort((a: number, b: number) => b - a);
        let c = 0;
        const pts: [number, number][] = [[0, 0]];
        v.forEach((x: number, j: number) => {
          c += x;
          pts.push([(100 * (j + 1)) / v.length, 100 * c]);
        });
        return { name: `${l.name} (${l.width})`, points: pts, color: PALETTE[i % PALETTE.length] };
      });
    const o: any = lineOption(series, { legend: true, xName: "% of units" });
    o.yAxis = { ...o.yAxis, min: 0, max: 100, axisLabel: { ...(o.yAxis?.axisLabel ?? {}), formatter: "{value} %" } };
    o.xAxis = { ...o.xAxis, min: 0, max: 100 };
    o.series.push({ name: "even", type: "line", data: [[0, 0], [100, 100]], showSymbol: false, silent: true, lineStyle: { type: "dashed", width: 1, color: theme().text3 } });
    return o;
  }, [layers]);
  return (
    <>
      <Chart option={option} height={260} />
      <div className="muted small">Curves near the diagonal: every unit matters equally. Curves that rise steeply: a few units do the work, the rest could go.</div>
    </>
  );
}

function Dynamics({ data, metric }: { data: any; metric: Dyn }) {
  const spec = DYN.find((d) => d.id === metric)!;
  const option = useMemo(() => {
    const names: string[] = (data.meta?.layers ?? []).map((l: any) => l.name);
    const all = names.length ? names : Object.keys(data.series[data.series.length - 1]?.layers ?? {});
    const series = all.map((n, i) => ({
      name: n,
      color: PALETTE[i % PALETTE.length],
      points: data.series
        .map((s: any) => [s.iter, s.layers?.[n]?.[metric]] as [number, number])
        .filter((p: [number, number]) => p[1] != null && (!spec.log || p[1] > 0)),
    }));
    const o: any = lineOption(series, { legend: true, logY: spec.log, xName: "step" });
    if (spec.log) o.yAxis = { ...o.yAxis, axisLabel: { ...(o.yAxis?.axisLabel ?? {}), formatter: (v: number) => v.toExponential(0) } };
    if (metric === "update_ratio" && o.series.length) {
      o.series[o.series.length - 1].markLine = { silent: true, symbol: "none", data: [{ yAxis: 1e-3 }], lineStyle: { type: "dashed", color: theme().text2, width: 1.5 }, label: { formatter: "healthy ≈ 1e-3", color: theme().text2, position: "insideEndTop" } };
    }
    if (metric === "dead_frac") o.yAxis = { ...o.yAxis, min: 0, max: 1 };
    return o;
  }, [data, metric]);
  return <Chart option={option} height={280} />;
}
