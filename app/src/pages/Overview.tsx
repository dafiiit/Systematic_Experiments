import { Link, useNavigate } from "react-router-dom";
import { useApi } from "../api";
import { useDataset } from "../dataset";
import { fmtAgo, fmtBytes, fmtNum, runDuration, fmtDuration } from "../fmt";
import { DataTable, Empty, ErrorBox, Level, Loading, RunLink, Stat, Status } from "../components/ui";

export default function Overview() {
  const [ds] = useDataset();
  const { data, error } = useApi<any>(`/api/overview${ds ? `?dataset=${encodeURIComponent(ds)}` : ""}`, 4000);
  const nav = useNavigate();
  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const c = data.counts;
  const failed = ["failed", "crashed", "diverged", "oom", "timeout", "killed"].reduce((a, s) => a + (c.status[s] ?? 0), 0);

  if (c.runs === 0) {
    return (
      <div className="page">
        <div className="page-head"><h1>Welcome</h1></div>
        <div className="panel">
          <h2>Record your first run</h2>
          <p>Add one line to a training script:</p>
          <pre className="log">{`import sx

run = sx.init(config=args, benchmark="my-task")   # captures code, env, hardware, seed
for step in range(run.restore(model, opt), steps):  # restore = continue from a checkpoint
    ...
    sx.log({"train/loss": loss, "val/acc": acc}, step=step)
    sx.checkpoint(step, model, opt)`}</pre>
          <p className="muted">or run any script as a recorded run: <code>sx run -- python train.py</code></p>
        </div>
      </div>
    );
  }

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Overview</h1>
          <div className="sub">Everything recorded in this workspace.</div>
        </div>
      </div>
      <div className="grid g4" style={{ marginBottom: 14 }}>
        <Stat label="Runs" value={c.runs} hint={`${c.kinds.trial ?? 0} sweep trials · ${c.kinds.candidate ?? 0} candidates`} />
        <Stat label="Running" value={c.status.running ?? 0} hint={`${c.status.finished ?? 0} finished`} />
        <Stat label="Failed" value={failed} hint={["diverged", "oom", "crashed"].map((s) => `${c.status[s] ?? 0} ${s}`).join(" · ")} />
        <Stat label="Checkpoints on disk" value={fmtBytes(c.checkpoints_bytes)} hint={`${c.sweeps} sweeps · ${c.evals} evals`} />
      </div>

      <div className="grid g3">
        <div className="panel flush span2">
          <div className="panel-head" style={{ padding: "12px 16px 0" }}>
            <h2>{data.running.length ? "Running now" : "Recent runs"}</h2>
            <Link to="/runs">All runs →</Link>
          </div>
          <DataTable
            rows={data.running.length ? data.running : data.recent}
            rowKey={(r: any) => r.id}
            onRowClick={(r: any) => nav(`/runs/${r.id}`)}
            cols={[
              { key: "id", label: "Run", render: (r: any) => <RunLink id={r.id} name={r.name} /> },
              { key: "status", label: "Status", render: (r: any) => <Status s={r.status} /> },
              { key: "kind", label: "Kind", render: (r: any) => <span className="muted">{r.kind}{r.sweep ? ` · ${r.sweep}` : ""}</span> },
              { key: "best", label: "Best", num: true, render: (r: any) => fmtNum(r.best) },
              { key: "metric", label: "Metric", render: (r: any) => <span className="muted mono">{r.best_metric ?? ""}</span> },
              { key: "dur", label: "Duration", num: true, render: (r: any) => fmtDuration(runDuration(r)) },
              { key: "created", label: "Started", render: (r: any) => <span className="muted">{fmtAgo(r.created)}</span> },
            ]}
          />
        </div>

        <div className="stack">
          <div className="panel">
            <div className="panel-head">
              <h2>Benchmarks</h2>
              <Link to="/benchmarks">All →</Link>
            </div>
            {data.benchmarks.length === 0 && <Empty>No benchmarks. <code>sx benchmark create</code></Empty>}
            {data.benchmarks.map((b: any) => (
              <Link key={b.id} to={`/benchmarks/${b.id}`} style={{ display: "block", color: "inherit", padding: "6px 0", borderBottom: "1px solid var(--border)" }}>
                <div className="row">
                  <strong>{b.id}</strong>
                  <span className="spacer" />
                  {b.best && <Level l={b.best.level} />}
                </div>
                <div className="muted small">
                  {b.metric} ({b.mode}) · {b.groups ?? 0} experiments
                  {b.best?.mean != null && <> · best {fmtNum(b.best.mean)} ± {fmtNum(b.best.std, 2)} (n={b.best.n})</>}
                </div>
              </Link>
            ))}
          </div>
          <div className="panel">
            <div className="panel-head">
              <h2>Sweeps</h2>
              <Link to="/sweeps">All →</Link>
            </div>
            {data.sweeps.length === 0 && <Empty>No sweeps yet.</Empty>}
            {data.sweeps.slice(0, 5).map((s: any) => (
              <Link key={s.id} to={`/sweeps/${s.id}`} style={{ display: "block", color: "inherit", padding: "6px 0", borderBottom: "1px solid var(--border)" }}>
                <div className="row">
                  <strong>{s.name}</strong>
                  <span className="spacer" />
                  <span className="muted small">{s.status}</span>
                </div>
                <div className="muted small">{s.strategy} · budget {s.budget} · {s.metric}</div>
              </Link>
            ))}
          </div>
          <div className="panel">
            <div className="panel-head">
              <h2>Devices</h2>
              <Link to="/devices">All →</Link>
            </div>
            {data.devices.map((d: any) => (
              <Link key={d.id} to={`/devices/${d.id}`} style={{ display: "block", color: "inherit", padding: "4px 0" }}>
                <strong>{d.id}</strong> <span className="muted small">{d.chip} · {d.memory_gb} GB</span>
              </Link>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
