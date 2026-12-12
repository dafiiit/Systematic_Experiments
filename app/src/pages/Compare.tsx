import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useApi } from "../api";
import { Chart, lineOption, PALETTE } from "../components/Chart";
import { Empty, ErrorBox, Info, Loading, RunLink, Seg, Status } from "../components/ui";
import { improvementRate, TONE_COLOR, trend } from "../trend";
import { fmtNum } from "../fmt";

export default function Compare() {
  const [params] = useSearchParams();
  const runs = params.get("runs") ?? "";
  const { data, error } = useApi<any>(runs ? `/api/compare?runs=${runs}` : null);
  const [smoothing, setSmoothing] = useState(0);
  const [view, setView] = useState<"value" | "rate">("value");
  if (!runs) return <div className="page"><Empty>Select runs on the <Link to="/runs">Runs</Link> page to compare them.</Empty></div>;
  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const color = (i: number) => PALETTE[i % PALETTE.length];
  const keys = Object.keys(data.series).sort().filter((k) => view === "value" || data.runs.some((r: any) => (data.series[k][r.id] ?? []).length >= 4));
  return (
    <div className="page">
      <div className="crumbs"><Link to="/runs">Runs</Link> / compare</div>
      <div className="page-head">
        <h1>Compare {data.runs.length} runs</h1>
        <div className="row">
        <Seg options={[{ id: "value", label: "Values" }, { id: "rate", label: "Improvement rate" }]} value={view} onChange={setView} /><Info k="rate" />
        <label className="row small muted">
          Smoothing
          <input type="range" min={0} max={0.99} step={0.01} value={smoothing} onChange={(e) => setSmoothing(Number(e.target.value))} />
          <span className="mono">{smoothing.toFixed(2)}</span>
        </label>
        <Info k="smoothing" />
        </div>
      </div>
      <div className="panel" style={{ marginBottom: 14 }}>
        <div className="legend">
          {data.runs.map((r: any, i: number) => (
            <span key={r.id}>
              <i style={{ background: color(i), height: 4 }} />
              <RunLink id={r.id} name={r.name} /> <Status s={r.status} /> <span className="muted small">seed {r.seed} · {r.accelerator ?? "?"}</span>
            </span>
          ))}
        </div>
      </div>
      <div className="chart-grid" style={{ marginBottom: 16 }}>
        {keys.map((k) => (
          <div key={k} className="panel">
            <div className="chart-title"><span style={{ color: "var(--text)" }}>{k}<Info k={k} /></span></div>
            <div className="small" style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 2 }}>
              {data.runs.map((r: any, i: number) => {
                const tr = trend((data.series[k][r.id] ?? []).map((p: any) => [p[0], p[1]]), k);
                return tr ? <span key={r.id} style={{ color: TONE_COLOR[tr.tone] }} title={`${r.id}: ${tr.label}`}><i style={{ display: "inline-block", width: 8, height: 3, background: color(i), marginRight: 3, verticalAlign: "middle" }} />{tr.rate > 0 ? "+" : ""}{tr.rate.toFixed(1)} %</span> : null;
              })}
            </div>
            <Chart
              height={210}
              option={(() => {
                const o: any = lineOption(
                  data.runs.map((r: any, i: number) => {
                    const pts = (data.series[k][r.id] ?? []).map((p: any) => [p[0], p[1]]) as [number, number][];
                    return { name: r.id, color: color(i), points: view === "rate" ? improvementRate(pts, k) : pts };
                  }),
                  { smoothing, xName: "step" },
                );
                if (view === "rate" && o.series?.length) o.series[o.series.length - 1].markLine = { silent: true, symbol: "none", lineStyle: { color: "#9a9a92", type: "dashed" }, data: [{ yAxis: 0 }] };
                return o;
              })()}
            />
          </div>
        ))}
      </div>
      {data.arch && (
        <div className="panel flush" style={{ marginBottom: 16 }}>
          <h2>Architecture differences<Info k="graph" /></h2>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>module</th>{data.runs.map((r: any, i: number) => <th key={r.id} style={{ color: color(i) }}>{r.id}</th>)}</tr>
              </thead>
              <tbody>
                <tr>
                  <td className="mono muted">model</td>
                  {data.runs.map((r: any) => {
                    const s = data.arch.summary[r.id];
                    return <td key={r.id} className="mono">{s ? <>{s.type} · {fmtNum(s.params / 1e6, 3)} M params · {s.modules} modules{s.describe && <div className="muted small">{s.describe}</div>}</> : <span className="muted">not recorded</span>}</td>;
                  })}
                </tr>
                {data.arch.diff.map((d: any) => (
                  <tr key={d.name}>
                    <td className="mono">{d.name}</td>
                    {data.runs.map((r: any) => {
                      const c = d.cells[r.id];
                      return <td key={r.id} className="mono small">{c ? <>{c.type}<span className="muted"> {c.extra}</span>{c.shape && <div className="muted">→ {c.shape.join("×")} · {fmtNum(c.params, 3)} p</div>}</> : <span className="muted">—</span>}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="muted small" style={{ padding: "8px 14px" }}>{data.arch.diff.length ? `${data.arch.diff.length} layers differ` : "Identical layers"}; {data.arch.same} layers identical in all runs.</div>
        </div>
      )}
      <div className="grid g2">
        <div className="panel flush">
          <h2>Config differences</h2>
          {Object.keys(data.config_diff).length === 0 ? (
            <Empty>Identical configs.</Empty>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>key</th>
                    {data.runs.map((r: any, i: number) => <th key={r.id} style={{ color: color(i) }}>{r.id}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(data.config_diff).map(([k, vals]: any) => (
                    <tr key={k}>
                      <td className="mono">{k}</td>
                      {data.runs.map((r: any) => <td key={r.id} className="mono">{fmtNum(vals[r.id], 5)}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
        <div className="panel flush">
          <h2>Shared config</h2>
          <table>
            <tbody>
              {Object.entries(data.config_same).map(([k, v]: any) => (
                <tr key={k}><td className="mono muted">{k}</td><td className="mono">{fmtNum(v, 5)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
