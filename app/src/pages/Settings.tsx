import { useState } from "react";
import { isTauri, post, useApi } from "../api";
import { ErrorBox, Loading } from "../components/ui";
import { fmtAgo, fmtBytes } from "../fmt";
import { AUTO_OPTIONS, getAutoSync, setAutoSync, syncSummary, UpdatePanel } from "../components/AppActions";

export default function Settings() {
  const { data, error, reload } = useApi<any>("/api/info");
  const { data: sync, reload: reloadSync } = useApi<any>("/api/sync");
  const [syncing, setSyncing] = useState(false);
  const syncNow = () =>
    run(async () => {
      setSyncing(true);
      try {
        const r = await post("/api/sync", {});
        if (!r.ok) throw new Error(r.error);
        reloadSync();
        return syncSummary(r);
      } finally {
        setSyncing(false);
      }
    });
  const [auto, setAuto] = useState(getAutoSync());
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
          <h2>Sharing between machines</h2>
          {!sync ? <Loading /> : sync.shared ? (
            <>
              <dl className="kv" style={{ marginBottom: 10 }}>
                <dt>Remote</dt><dd className="mono" style={{ overflowWrap: "anywhere" }}>{sync.remote ?? "none (local history only)"}</dd>
                <dt>This machine</dt><dd className="mono">{sync.device} <span className="muted">(suffix of new run ids)</span></dd>
                <dt>Unsent changes</dt><dd>{sync.local_changes} files{sync.ahead ? `, ${sync.ahead} commits not pushed` : ""}</dd>
                {sync.last_commit && <><dt>Last sync</dt><dd>{fmtAgo(sync.last_commit.time)} · <span className="muted">{sync.last_commit.message}</span></dd></>}
                <dt>Checkpoints</dt><dd className="mono" style={{ overflowWrap: "anywhere" }}>{sync.checkpoints_dir ? `mirrored to ${sync.checkpoints_dir}` : <span className="muted">stay on each machine</span>}</dd>
              </dl>
              <button className="primary" disabled={syncing} onClick={syncNow}>{syncing ? "Syncing…" : "Sync now"}</button>
              <div className="muted small" style={{ marginTop: 6 }}>Sends this machine's new runs, notes and proposals and receives the other machines'. Also <code>sx sync</code> or the <em>Sync</em> button in the sidebar.</div>
              <div className="row" style={{ marginTop: 10 }}>
                <label className="small">Sync automatically while the app is open</label>
                <select value={auto} onChange={(e) => { const v = Number(e.target.value); setAuto(v); setAutoSync(v); }}>
                  {AUTO_OPTIONS.map((m) => <option key={m} value={m}>{m ? `every ${m} min` : "off"}</option>)}
                </select>
              </div>
            </>
          ) : (
            <div className="small">
              <p>This workspace lives only on this machine. To use it on another one, share it through a git repository (e.g. a private GitHub repo; checkpoints are not uploaded):</p>
              <ol style={{ paddingLeft: 18, lineHeight: 1.7 }}>
                <li>Create an <strong>empty</strong> repository on GitHub.</li>
                <li>Here: <code>sx sync init --remote git@github.com:you/repo.git --device mac</code></li>
                <li>Other machine: install sx, clone the project, then the same command with another <code>--device</code> (e.g. <code>pc</code>).</li>
                <li>Then press <em>Sync now</em> here or run <code>sx sync</code> whenever you want to exchange results.</li>
              </ol>
              <p className="muted">Optional: <code>--checkpoints-dir "~/Library/CloudStorage/GoogleDrive-…/My Drive/sx-checkpoints"</code> mirrors checkpoints into Google Drive; runs fetch missing ones from there.</p>
            </div>
          )}
        </div>
        <div className="panel">
          <h2>App updates</h2>
          <UpdatePanel />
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
