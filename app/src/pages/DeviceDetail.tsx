import { useEffect, useMemo, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { get, post, useApi } from "../api";
import { base, Chart, PALETTE, theme } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Info, Loading, RunLink } from "../components/ui";
import { fmtNum, fmtPct } from "../fmt";
import { EvalsTable } from "./RunDetail";

const CATS = ["matmul", "conv", "attention", "norm", "activation", "elementwise", "memory", "reduction", "pool", "other"];
const catColor = (c: string) => PALETTE[CATS.indexOf(c) >= 0 ? CATS.indexOf(c) % PALETTE.length : 9];

export default function DeviceDetail() {
  const { id } = useParams();
  const [params] = useSearchParams();
  const { data, error, reload } = useApi<any>(`/api/devices/${id}`);
  const [cal, setCal] = useState<any>(null);
  useEffect(() => {
    if (cal?.status !== "running") return;
    const t = setInterval(async () => {
      const s = await get("/api/devices/calibrate");
      setCal(s);
      if (s.status !== "running") reload();
    }, 2000);
    return () => clearInterval(t);
  }, [cal?.status]);
  const calibrate = async () => setCal(await post("/api/devices/calibrate"));
  const profileId = params.get("profile");
  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const d = data.device;
  const w = data.workload;
  return (
    <div className="page">
      <div className="crumbs"><Link to="/devices">Devices</Link> / {d.id}</div>
      <div className="page-head">
        <div>
          <h1>{d.id}</h1>
          <div className="sub">
            {d.chip} · {d.memory_gb} GB · {d.os} {d.gpu?.cores ? `· ${d.gpu.cores}-core GPU` : ""}
          </div>
        </div>
      </div>

      <div className="grid g3" style={{ marginBottom: 14 }}>
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <h2 style={{ margin: 0 }}>Measured peaks<Info k="calibrate" /></h2>
            <button className={d.peaks ? "" : "primary"} disabled={cal?.status === "running"} onClick={calibrate}>
              {cal?.status === "running" ? `Calibrating… ${Math.round((Date.now() / 1000) - cal.started)} s` : d.peaks ? "Re-calibrate" : "Calibrate now"}
            </button>
          </div>
          {cal?.status === "failed" && <div className="error small">{cal.error}</div>}
          {cal?.status === "running" && <div className="muted small">Measuring matmul throughput and memory bandwidth (about a minute; other training on this machine slows it down and lowers the numbers).</div>}
          {d.peaks ? (
            <table>
              <thead><tr><th>Accel.</th><th className="num">GFLOP/s</th><th className="num">GB/s</th><th className="num">Ridge</th></tr></thead>
              <tbody>
                {Object.entries(d.peaks).map(([k, p]: any) => (
                  <tr key={k}><td className="chip">{k}</td><td className="num">{fmtNum(p.gflops, 4)}</td><td className="num">{fmtNum(p.gbps, 4)}</td><td className="num">{fmtNum(p.gflops / p.gbps, 3)}</td></tr>
                ))}
              </tbody>
            </table>
          ) : (
            <Empty>Not measured yet. Click <strong>Calibrate now</strong> (or run <code>sx device calibrate</code>) to measure matmul throughput and memory bandwidth, needed for the roofline view.</Empty>
          )}
          <div className="muted small" style={{ marginTop: 8 }}>Ridge = FLOP/byte above which an op is compute-bound on this accelerator.<Info k="roofline" /></div>
        </div>
        <div className="panel span2">
          <h2>Where inference time goes ({data.profiles.length} profiles)</h2>
          {data.profiles.length === 0 ? (
            <Empty>No profiles yet. Use <code>sx.evaluate(..., profile=True)</code>.</Empty>
          ) : (
            <CategoryBars byAcc={w.by_accelerator} />
          )}
        </div>
      </div>

      {data.profiles.length > 0 && (
        <div className="grid g2" style={{ marginBottom: 14 }}>
          <div className="panel">
            <h2>Roofline</h2>
            <Roofline points={w.roofline} peaks={d.peaks} />
            <div className="muted small">Each point is one op type in one profile; bytes are estimated from input shapes. Points far below the roof are inefficiently executed.</div>
          </div>
          <div className="panel flush">
            <h2>Hottest ops (all models on this device)</h2>
            <DataTable
              rows={w.top_ops}
              rowKey={(o: any) => o.op}
              maxHeight={380}
              cols={[
                { key: "op", label: "Op", render: (o: any) => <span className="mono">{o.op.replace("aten::", "")}</span> },
                { key: "cat", label: "Category", render: (o: any) => <span className="chip" style={{ color: catColor(o.category) }}>{o.category}</span> },
                { key: "share", label: "Avg share", num: true, sort: (o: any) => o.share, render: (o: any) => fmtPct(o.share) },
                { key: "bound", label: "Bound", render: (o: any) => <span className="muted small">{Object.entries(o.bound).map(([k, v]) => `${k}×${v}`).join(" ") || "–"}</span> },
                { key: "n", label: "Profiles", num: true, render: (o: any) => o.profiles },
              ]}
            />
          </div>
        </div>
      )}

      {profileId && <ProfileView id={profileId} />}

      {data.profiles.length > 0 && (
        <div className="panel flush" style={{ marginBottom: 14 }}>
          <h2>Profiles</h2>
          <DataTable
            rows={data.profiles}
            rowKey={(p: any) => p.id}
            cols={[
              { key: "id", label: "Profile", render: (p: any) => <Link to={`/devices/${d.id}?profile=${p.id}`} className="mono">{p.id}</Link> },
              { key: "run", label: "Run", render: (p: any) => (p.run ? <RunLink id={p.run} /> : "–") },
              { key: "acc", label: "Accel.", render: (p: any) => <span className="chip">{p.accelerator}</span> },
              { key: "model", label: "Model", render: (p: any) => <span className="muted">{p.model?.class} · {p.model?.params?.toLocaleString()} params</span> },
              { key: "shape", label: "Input", render: (p: any) => <span className="mono muted">[{(p.input_shape ?? []).join("×")}]</span> },
              { key: "t", label: "µs / inference", num: true, render: (p: any) => fmtNum(p.total_us, 4) },
              {
                key: "mix",
                label: "Mix",
                render: (p: any) => (
                  <div className="bar" style={{ width: 160 }}>
                    {Object.entries(p.by_category ?? {}).map(([c, s]: any) => <span key={c} title={`${c} ${fmtPct(s)}`} style={{ width: `${s * 100}%`, background: catColor(c) }} />)}
                  </div>
                ),
              },
            ]}
          />
        </div>
      )}

      <h2>Evaluations on this device</h2>
      <EvalsTable evals={data.evals} />
    </div>
  );
}

function CategoryBars({ byAcc }: { byAcc: Record<string, Record<string, number>> }) {
  const option = useMemo(() => {
    const b = base();
    const t = theme();
    const accs = Object.keys(byAcc);
    const cats = CATS.filter((c) => accs.some((a) => byAcc[a][c]));
    return {
      ...b,
      legend: { top: 0, textStyle: { color: t.text2, fontSize: 11 } },
      grid: { left: 8, right: 16, top: 30, bottom: 8, containLabel: true },
      tooltip: { ...(b.tooltip as any), trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: any) => fmtPct(v) },
      xAxis: { ...(b.xAxis as any), type: "value", max: 1, axisLabel: { ...(b.xAxis as any).axisLabel, formatter: (v: number) => `${v * 100}%` } },
      yAxis: { ...(b.yAxis as any), type: "category", data: accs },
      series: cats.map((c) => ({ name: c, type: "bar", stack: "x", data: accs.map((a) => byAcc[a][c] ?? 0), itemStyle: { color: catColor(c) }, barWidth: 22 })),
    } as any;
  }, [byAcc]);
  return <Chart option={option} height={Math.max(120, 60 + Object.keys(byAcc).length * 44)} />;
}

function Roofline({ points, peaks }: { points: any[]; peaks: any }) {
  const option = useMemo(() => {
    const b = base();
    const t = theme();
    const accs = [...new Set(points.map((p) => p.accelerator))];
    const xs = points.map((p) => p.intensity);
    const xmin = Math.max(1e-3, Math.min(...xs, 0.1) / 2);
    const xmax = Math.max(...xs, 100) * 2;
    const roofs = Object.entries(peaks ?? {})
      .filter(([k]) => accs.includes(k))
      .map(([k, p]: any) => ({
        name: `roof ${k}`, type: "line", showSymbol: false, silent: true,
        lineStyle: { color: t.text3, type: "dashed", width: 1 },
        data: [xmin, p.gflops / p.gbps, xmax].map((x) => [x, Math.min(p.gflops, p.gbps * x)]),
      }));
    return {
      ...b,
      legend: { top: 0, textStyle: { color: t.text2, fontSize: 11 } },
      grid: { left: 8, right: 16, top: 30, bottom: 20, containLabel: true },
      tooltip: { ...(b.tooltip as any), trigger: "item", formatter: (p: any) => (p.data?.o ? `${p.data.o.op}<br/>${fmtNum(p.data.o.intensity, 3)} FLOP/B · ${fmtNum(p.data.o.gflops, 3)} GFLOP/s<br/>${fmtPct(p.data.o.share)} of time` : p.seriesName) },
      xAxis: { ...(b.xAxis as any), type: "log", name: "FLOP / byte", nameLocation: "middle", nameGap: 22, min: xmin, max: xmax, splitLine: { show: true, lineStyle: { color: t.border, type: "dashed" } } },
      yAxis: { ...(b.yAxis as any), type: "log", name: "GFLOP/s" },
      series: [
        ...accs.map((a, i) => ({
          name: a, type: "scatter", data: points.filter((p) => p.accelerator === a).map((o) => ({ value: [o.intensity, o.gflops], o })),
          symbolSize: (_v: any, p: any) => 5 + Math.sqrt(p.data.o.share) * 22, itemStyle: { color: PALETTE[i % PALETTE.length], opacity: 0.7 },
        })),
        ...roofs,
      ],
    } as any;
  }, [points, peaks]);
  if (!points.length) return <Empty>No ops with FLOP counts.</Empty>;
  return <Chart option={option} height={340} />;
}

function ProfileView({ id }: { id: string }) {
  const { data } = useApi<any>(`/api/profiles/${id}`);
  if (!data) return <Loading />;
  return (
    <div className="panel flush" style={{ marginBottom: 14 }}>
      <div className="panel-head" style={{ padding: "12px 16px 0" }}>
        <h2>
          Profile <span className="mono">{data.id}</span> · {data.accelerator} · {fmtNum(data.total_us, 4)} µs per inference
        </h2>
        {data.run && <RunLink id={data.run} />}
      </div>
      <DataTable
        rows={data.ops}
        rowKey={(o: any) => o.op}
        maxHeight={420}
        initialSort={{ key: "share", dir: -1 }}
        cols={[
          { key: "op", label: "Op", render: (o: any) => <span className="mono">{o.op.replace("aten::", "")}</span> },
          { key: "cat", label: "Category", render: (o: any) => <span className="chip" style={{ color: catColor(o.category) }}>{o.category}</span> },
          { key: "share", label: "Share", num: true, sort: (o: any) => o.share, render: (o: any) => fmtPct(o.share) },
          { key: "self", label: "Self µs", num: true, sort: (o: any) => o.self_us, render: (o: any) => fmtNum(o.self_us, 3) },
          { key: "calls", label: "Calls", num: true, render: (o: any) => fmtNum(o.calls, 3) },
          { key: "flops", label: "FLOPs", num: true, sort: (o: any) => o.flops, render: (o: any) => (o.flops ? fmtNum(o.flops, 3) : "–") },
          { key: "int", label: "FLOP/B", num: true, sort: (o: any) => o.intensity, render: (o: any) => fmtNum(o.intensity, 3) },
          { key: "gf", label: "GFLOP/s", num: true, render: (o: any) => fmtNum(o.achieved_gflops, 3) },
          { key: "bound", label: "Bound", render: (o: any) => <span className="muted">{o.bound ?? "–"}</span> },
        ]}
      />
    </div>
  );
}
