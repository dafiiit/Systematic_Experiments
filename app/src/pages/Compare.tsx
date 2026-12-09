import { useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useApi } from "../api";
import { Chart, lineOption, PALETTE } from "../components/Chart";
import { Empty, ErrorBox, Loading, RunLink, Status } from "../components/ui";
import { fmtNum } from "../fmt";

export default function Compare() {
  const [params] = useSearchParams();
  const runs = params.get("runs") ?? "";
  const { data, error } = useApi<any>(runs ? `/api/compare?runs=${runs}` : null);
  const [smoothing, setSmoothing] = useState(0);
  if (!runs) return <div className="page"><Empty>Select runs on the <Link to="/runs">Runs</Link> page to compare them.</Empty></div>;
  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const color = (i: number) => PALETTE[i % PALETTE.length];
  const keys = Object.keys(data.series).sort();
  return (
    <div className="page">
      <div className="crumbs"><Link to="/runs">Runs</Link> / compare</div>
      <div className="page-head">
        <h1>Compare {data.runs.length} runs</h1>
        <label className="row small muted">
          Smoothing
          <input type="range" min={0} max={0.99} step={0.01} value={smoothing} onChange={(e) => setSmoothing(Number(e.target.value))} />
          <span className="mono">{smoothing.toFixed(2)}</span>
        </label>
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
            <div className="chart-title">{k}</div>
            <Chart
              height={210}
              option={lineOption(
                data.runs.map((r: any, i: number) => ({ name: r.id, color: color(i), points: (data.series[k][r.id] ?? []).map((p: any) => [p[0], p[1]]) })),
                { smoothing, xName: "step" },
              )}
            />
          </div>
        ))}
      </div>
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
