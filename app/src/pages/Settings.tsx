import { useState } from "react";
import { isTauri, post, useApi } from "../api";
import { ErrorBox, Loading } from "../components/ui";
import { fmtBytes } from "../fmt";

export default function Settings() {
  const { data, error, reload } = useApi<any>("/api/info");
  const [msg, setMsg] = useState<string | null>(null);
  const [path, setPath] = useState("");
  const [err, setErr] = useState<string | null>(null);

  const run = async (fn: () => Promise<string>) => {
    setErr(null);
    setMsg(null);
    try {
      setMsg(await fn());
    } catch (e: any) {
      setErr(String(e.message ?? e));
    }
  };
  const switchTo = (p: string) =>
    run(async () => {
      const r = await post("/api/workspace", { path: p });
      reload();
      setTimeout(() => window.location.reload(), 200);
      return `Switched to ${r.workspace}`;
    });

  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Settings</h1>
          <div className="sub">sx {data.version} · {isTauri ? "desktop app (stdio backend, no network port)" : "web app"}</div>
        </div>
      </div>
      <ErrorBox error={err} />
      {msg && <div className="note" style={{ marginBottom: 14 }}>{msg}</div>}
      <div className="grid g2">
        <div className="panel">
          <h2>Workspace</h2>
          <dl className="kv" style={{ marginBottom: 14 }}>
            <dt>Project</dt><dd className="mono">{data.project}</dd>
            <dt>Data</dt><dd className="mono">{data.workspace}</dd>
            <dt>Host</dt><dd className="mono">{data.host}</dd>
          </dl>
          <h3>Known workspaces</h3>
          {data.workspaces.map((w: string) => (
            <div key={w} className="row" style={{ padding: "4px 0" }}>
              <span className="mono small" style={{ flex: 1, overflowWrap: "anywhere" }}>{w}</span>
              {w === data.workspace ? <span className="muted small">current</span> : <button onClick={() => switchTo(w)}>Open</button>}
            </div>
          ))}
          <div className="row" style={{ marginTop: 10 }}>
            <input style={{ flex: 1 }} placeholder="/path/to/project" value={path} onChange={(e) => setPath(e.target.value)} />
            <button onClick={() => switchTo(path)} disabled={!path}>Open project</button>
          </div>
          <div className="muted small" style={{ marginTop: 6 }}>Projects appear here after <code>sx init</code> or their first run.</div>
        </div>
        <div className="panel">
          <h2>Maintenance</h2>
          <div className="stack">
            <div>
              <button onClick={() => run(async () => { const r = await post("/api/gc", {}); return `Deleted ${r.deleted_checkpoints} checkpoints, freed ${fmtBytes(r.freed_bytes)}.`; })}>
                Apply checkpoint retention
              </button>
              <div className="muted small">Keeps last/best/pinned checkpoints per run and only the top-k trials per sweep.</div>
            </div>
            <div>
              <button onClick={() => run(async () => { const r = await post("/api/reindex", {}); return `Re-indexed ${r.runs} runs, ${r.sweeps} sweeps, ${r.evals} evals.`; })}>
                Rebuild index
              </button>
              <div className="muted small">The files in <code>.sx/</code> are the source of truth; the SQLite index can always be rebuilt from them.</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
