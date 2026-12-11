import { useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useApi } from "../api";
import { SweepFindings } from "../components/Findings";
import { base, Chart, PALETTE, STATUS_COLORS, theme } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Loading, RunLink, Stat, Status } from "../components/ui";
import { fmtDuration, fmtNum, fmtPct } from "../fmt";

export default function SweepDetail() {
  const { id } = useParams();
  const { data, error } = useApi<any>(`/api/sweeps/${id}?top=10`, 5000);
  const live = data?.sweep?.status === "running";
  const { data: curves } = useApi<any>(`/api/sweeps/${id}/curves?max_points=100`, live ? 5000 : false);
  const nav = useNavigate();
  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const s = data.sweep;
  const tunable = Object.entries(s.space).filter(([, p]: any) => p.type !== "fixed").map(([k]) => k);
  const fixed = Object.entries(s.space).filter(([, p]: any) => p.type === "fixed");
  const failed = data.trials.filter((t: any) => !["finished", "running", "queued"].includes(t.status)).length;
  const best = data.best[0];

  return (
    <div className="page">
      <div className="crumbs"><Link to="/sweeps">Sweeps</Link> / {s.id}</div>
      <div className="page-head">
        <div>
          <h1>{s.name}</h1>
          <div className="sub">
            {s.description || "–"} <span className="muted">· {s.strategy} · objective <span className="mono">{s.metric}</span> ({s.mode})
            {s.benchmark && <> · <Link to={`/benchmarks/${s.benchmark}`}>{s.benchmark}</Link></>}</span>
          </div>
        </div>
        <Link to={`/runs?sweep=${s.id}`}><button>Trials as runs →</button></Link>
      </div>

      <div className="grid g4" style={{ marginBottom: 14 }}>
        <Stat label="Trials" value={`${data.n} / ${s.budget}`} hint={s.status} />
        <Stat label="Best objective" value={fmtNum(best?.objective)} hint={best ? <RunLink id={best.id} /> : "–"} />
        <Stat label="Failed" value={failed} hint={Object.entries(data.counts).filter(([k]) => k !== "finished").map(([k, v]) => `${v} ${k}`).join(" · ") || "none"} />
        <Stat label="Fixed" value={fixed.length} hint={fixed.map(([k, p]: any) => `${k}=${p.value}`).join(", ") || "–"} />
      </div>

      <div className="grid g3" style={{ marginBottom: 14 }}>
        <div className="panel span2">
          <h2>All trials · parallel coordinates</h2>
          <ParallelCoords data={data} tunable={tunable} onPick={(rid) => nav(`/runs/${rid}`)} />
        </div>
        <div className="stack">
          <div className="panel">
            <h2>What matters</h2>
            <Importance imp={data.importance} />
            <div className="muted small">Share of objective variance explained by each parameter (η²); ρ = rank correlation.</div>
          </div>
          <div className="panel">
            <h2>Where it fails</h2>
            {data.failures.length === 0 ? (
              <div className="muted">{failed ? "Failures are spread out; no single region stands out." : "No failed trials."}</div>
            ) : (
              <ul className="warn-list">
                {data.failures.map((f: any) => (
                  <li key={f.param + f.range}>
                    <span className="mono">{f.param}</span> in <span className="mono">{f.range}</span>: {f.failed}/{f.total} failed{" "}
                    <span className="muted">({Object.entries(f.kinds).map(([k, v]) => `${v} ${k}`).join(", ")})</span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      <SweepFindings sweepId={s.id} live={live} />

      <div className="panel" style={{ marginBottom: 14 }}>
        <h2>Marginals · objective vs. each parameter</h2>
        <div className="chart-grid">
          {tunable.map((k) => (
            <div key={k}>
              <div className="chart-title">{k}</div>
              <Marginal points={data.marginals[k]} log={!!s.space[k].log} categorical={s.space[k].type === "choice"} onPick={(rid) => nav(`/runs/${rid}`)} />
            </div>
          ))}
        </div>
      </div>

      <div className="panel" style={{ marginBottom: 14 }}>
        <h2>Learning curves · {s.metric}</h2>
        {curves ? <Curves curves={curves} best={new Set(data.best.slice(0, 3).map((b: any) => b.id))} /> : <Loading />}
      </div>

      <div className="panel flush">
        <h2>Trials</h2>
        <DataTable
          rows={data.trials}
          rowKey={(t: any) => t.id}
          onRowClick={(t: any) => nav(`/runs/${t.id}`)}
          initialSort={{ key: "obj", dir: s.mode === "max" ? -1 : 1 }}
          maxHeight={520}
          cols={[
            { key: "trial", label: "#", num: true, sort: (t: any) => t.trial, render: (t: any) => t.trial },
            { key: "id", label: "Run", render: (t: any) => <RunLink id={t.id} /> },
            { key: "status", label: "Status", sort: (t: any) => t.status, render: (t: any) => <Status s={t.status} /> },
            { key: "obj", label: `${s.metric} (best)`, num: true, sort: (t: any) => t.objective, render: (t: any) => fmtNum(t.objective) },
            { key: "final", label: "final", num: true, sort: (t: any) => t.final, render: (t: any) => fmtNum(t.final) },
            { key: "pred", label: "Predicted", num: true, sort: (t: any) => t.proposal?.pred_mean, render: (t: any) => (t.proposal?.pred_mean != null ? <span title={`${fmtNum(t.proposal.pred_low, 4)} – ${fmtNum(t.proposal.pred_high, 4)}`}>{fmtNum(t.proposal.pred_mean, 4)}</span> : "–") },
            { key: "why", label: "Why", render: (t: any) => <span className="muted small" title={t.proposal?.explanation} style={{ display: "inline-block", maxWidth: 280, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{t.proposal?.changes?.join("; ") || t.proposal?.explanation || "–"}</span> },
            ...tunable.map((k) => ({ key: `p-${k}`, label: k, num: true, sort: (t: any) => t.params[k], render: (t: any) => fmtNum(t.params[k], 3) })),
            { key: "dur", label: "Duration", num: true, sort: (t: any) => (t.ended ?? 0) - t.created, render: (t: any) => fmtDuration(t.ended ? t.ended - t.created : null) },
          ]}
        />
      </div>
    </div>
  );
}

function Importance({ imp }: { imp: Record<string, any> }) {
  const entries = Object.entries(imp);
  if (!entries.length) return <Empty>Needs at least 4 finished trials.</Empty>;
  return (
    <div className="stack" style={{ gap: 8, marginBottom: 8 }}>
      {entries.map(([k, v]: any, i) => (
        <div key={k}>
          <div className="row small">
            <span className="mono">{k}</span>
            <span className="spacer" />
            <span className="mono">{fmtPct(v.share)}</span>
            {v.spearman != null && <span className="muted mono">ρ {v.spearman > 0 ? "+" : ""}{v.spearman.toFixed(2)}</span>}
          </div>
          <div className="bar"><span style={{ width: `${v.share * 100}%`, background: PALETTE[i % PALETTE.length] }} /></div>
        </div>
      ))}
    </div>
  );
}

function ParallelCoords({ data, tunable, onPick }: { data: any; tunable: string[]; onPick: (id: string) => void }) {
  const s = data.sweep;
  const t = theme();
  const option = useMemo(() => {
    const objs = data.trials.map((x: any) => x.objective).filter((v: any) => v != null);
    const lo = objs.length ? Math.min(...objs) : 0;
    const hi = objs.length ? Math.max(...objs) : 1;
    const failY = lo - (hi - lo || 1) * 0.08;
    const axes = tunable.map((k, i) => {
      const p = s.space[k];
      const ax: any = { dim: i, name: k, nameTextStyle: { color: t.text2, fontSize: 11 }, axisLabel: { color: t.text3, fontSize: 10 }, axisLine: { lineStyle: { color: t.border } } };
      if (p.type === "choice") return { ...ax, type: "category", data: p.values.map(String) };
      if (p.log) return { ...ax, type: "log", min: p.low, max: p.high };
      return { ...ax, type: "value", min: p.low, max: p.high };
    });
    axes.push({ dim: tunable.length, name: s.metric, type: "value", min: failY, max: hi, nameTextStyle: { color: t.text, fontSize: 11, fontWeight: "bold" }, axisLabel: { color: t.text3, fontSize: 10, formatter: (v: number) => (v < lo ? "failed" : fmtNum(v, 3)) }, axisLine: { lineStyle: { color: t.border } } } as any);
    const ok = data.trials.filter((x: any) => x.objective != null);
    const bad = data.trials.filter((x: any) => x.objective == null && x.status !== "running" && x.status !== "queued");
    const row = (x: any, y: number) => ({ value: [...tunable.map((k) => (s.space[k].type === "choice" ? String(x.params[k]) : x.params[k])), y], id: x.id });
    return {
      animation: false,
      parallelAxis: axes,
      parallel: { left: 40, right: 70, top: 30, bottom: 20 },
      visualMap: { show: false, dimension: tunable.length, min: lo, max: hi, inRange: { color: s.mode === "max" ? ["#7d8594", "#4C78A8", "#F58518"] : ["#F58518", "#4C78A8", "#7d8594"] }, seriesIndex: 0 },
      tooltip: { show: false },
      series: [
        { type: "parallel", data: ok.map((x: any) => row(x, x.objective)), lineStyle: { width: 1.6, opacity: 0.75 }, emphasis: { lineStyle: { width: 3, opacity: 1 } } },
        { type: "parallel", data: bad.map((x: any) => row(x, failY)), lineStyle: { width: 1.2, opacity: 0.6, color: STATUS_COLORS.failed, type: "dashed" } },
      ],
    } as any;
  }, [data, tunable, s, t]);
  return <Chart option={option} height={330} onClick={(p: any) => p?.data?.id && onPick(p.data.id)} />;
}

function Marginal({ points, log, categorical, onPick }: { points: any[]; log: boolean; categorical: boolean; onPick: (id: string) => void }) {
  const option = useMemo(() => {
    const objs = points.map((p) => p.y).filter((v) => v != null);
    const lo = objs.length ? Math.min(...objs) : 0;
    const hi = objs.length ? Math.max(...objs) : 1;
    const failY = lo - (hi - lo || 1) * 0.06;
    const cats = categorical ? [...new Set(points.map((p) => String(p.x)))] : undefined;
    const b = base();
    const conv = (p: any) => (categorical ? String(p.x) : p.x);
    const byStatus: Record<string, any[]> = {};
    for (const p of points) {
      if (p.status === "running" || p.status === "queued") continue;
      const key = p.y == null ? p.status : "finished";
      (byStatus[key] ??= []).push({ value: [conv(p), p.y ?? failY], id: p.id });
    }
    return {
      ...b,
      tooltip: { ...(b.tooltip as any), trigger: "item", formatter: (p: any) => `${p.data.id}<br/>${p.seriesName}: ${fmtNum(p.value[0], 4)} → ${p.value[1] < lo ? "failed" : fmtNum(p.value[1], 4)}` },
      xAxis: { ...(b.xAxis as any), type: categorical ? "category" : log ? "log" : "value", data: cats, scale: true },
      yAxis: { ...(b.yAxis as any), min: failY, axisLabel: { ...(b.yAxis as any).axisLabel, formatter: (v: number) => (v < lo ? "✗" : fmtNum(v, 3)) } },
      series: Object.entries(byStatus).map(([st, data]) => ({
        name: st, type: "scatter", data, symbolSize: st === "finished" ? 8 : 9, symbol: st === "finished" ? "circle" : "diamond",
        itemStyle: { color: st === "finished" ? PALETTE[0] : STATUS_COLORS[st] ?? STATUS_COLORS.failed, opacity: 0.85 },
      })),
    } as any;
  }, [points, log, categorical]);
  return <Chart option={option} height={200} onClick={(p: any) => p?.data?.id && onPick(p.data.id)} />;
}

function Curves({ curves, best }: { curves: any; best: Set<string> }) {
  const [onlyOk, setOnlyOk] = useState(false);
  const option = useMemo(() => {
    const b = base();
    const series = Object.entries(curves.trials)
      .filter(([, t]: any) => !onlyOk || t.status === "finished")
      .map(([id, t]: any) => {
        const isBest = best.has(id);
        const color = isBest ? PALETTE[1] : t.status === "finished" ? PALETTE[0] : STATUS_COLORS[t.status] ?? "#999";
        return {
          name: `${id} (#${t.trial})`, type: "line", showSymbol: false, data: t.points.map((p: any) => [p[0], p[1]]),
          lineStyle: { width: isBest ? 2.4 : 1, color, opacity: isBest ? 1 : 0.35 }, itemStyle: { color }, z: isBest ? 10 : 1,
          emphasis: { focus: "series", lineStyle: { width: 3, opacity: 1 } },
        };
      });
    return { ...b, tooltip: { ...(b.tooltip as any), trigger: "item", formatter: (p: any) => `${p.seriesName}<br/>step ${p.value[0]}: ${fmtNum(p.value[1])}` }, xAxis: { ...(b.xAxis as any), type: "value", name: "step" }, series } as any;
  }, [curves, best, onlyOk]);
  return (
    <>
      <div className="row small muted" style={{ marginBottom: 6 }}>
        <span><i style={{ display: "inline-block", width: 12, height: 3, background: PALETTE[1], verticalAlign: "middle" }} /> top 3</span>
        <span><i style={{ display: "inline-block", width: 12, height: 3, background: PALETTE[0], verticalAlign: "middle" }} /> finished</span>
        <span><i style={{ display: "inline-block", width: 12, height: 3, background: STATUS_COLORS.failed, verticalAlign: "middle" }} /> failed</span>
        <span className="spacer" />
        <label className="row"><input type="checkbox" checked={onlyOk} onChange={(e) => setOnlyOk(e.target.checked)} /> finished only</label>
      </div>
      <Chart option={option} height={280} />
    </>
  );
}
