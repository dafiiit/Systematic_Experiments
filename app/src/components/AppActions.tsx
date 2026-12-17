import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { get, post, useApi } from "../api";
import { fmtAgo } from "../fmt";

/* ------------------------------------------------------------------ sync */

const AUTO_KEY = "sx.autosync"; // minutes between automatic syncs, "0" = off
export const AUTO_OPTIONS = [0, 2, 5, 15, 30, 60];

export function getAutoSync(): number {
  const v = localStorage.getItem(AUTO_KEY);
  return v === null ? 5 : Number(v) || 0;
}

export function setAutoSync(min: number) {
  localStorage.setItem(AUTO_KEY, String(min));
  window.dispatchEvent(new Event("sx-autosync"));
}

export function syncSummary(r: any): string {
  if (!r) return "";
  if (!r.ok) return `Sync failed: ${r.error}`;
  return `Synced: ${r.committed ? "sent local changes" : "nothing new to send"}, received ${r.received?.length ?? 0} runs${r.conflicts?.length ? `, kept this machine's version of ${r.conflicts.length} files changed on both` : ""}${r.skipped_large?.length ? `, ${r.skipped_large.length} files too large to share` : ""}${r.checkpoints_mirrored ? `, mirrored ${r.checkpoints_mirrored} checkpoints` : ""}.`;
}

/** Sidebar: sync button with the time of the last sync; also runs the automatic sync while the app is open. */
export function SyncButton() {
  const [auto, setAuto] = useState(getAutoSync());
  const [running, setRunning] = useState(false);
  const { data, reload } = useApi<any>("/api/sync", running ? 2000 : 60000);
  const lastAuto = useRef(0);
  const job = data?.job;
  useEffect(() => {
    const f = () => setAuto(getAutoSync());
    window.addEventListener("sx-autosync", f);
    return () => window.removeEventListener("sx-autosync", f);
  }, []);
  useEffect(() => {
    if (running && job && job.status !== "running") {
      setRunning(false);
      window.dispatchEvent(new CustomEvent("sx-synced", { detail: job.result }));
    }
  }, [job?.status, job?.ended]);
  const start = async () => {
    setRunning(true);
    lastAuto.current = Date.now();
    await post("/api/sync", { background: true });
    reload();
  };
  // automatic sync: first one shortly after start, then every `auto` minutes
  useEffect(() => {
    if (!auto || !data?.shared) return;
    const tick = () => {
      if (!running && Date.now() - lastAuto.current >= auto * 60000) start();
    };
    const first = setTimeout(tick, lastAuto.current ? auto * 60000 : 20000);
    const t = setInterval(tick, 30000);
    return () => { clearTimeout(first); clearInterval(t); };
  }, [auto, data?.shared, running]);
  if (!data?.shared) return null;
  const busy = running || job?.status === "running";
  const failed = job?.status === "failed";
  const last = job?.ended && job.status === "done" ? job.ended : data.last_commit?.time;
  return (
    <div className="side-action">
      <button className={failed ? "danger" : ""} disabled={busy} onClick={start} title={failed ? job.result?.error : "Send this machine's results and get the other machines' (sx sync)"}>
        <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" className={busy ? "spin" : ""}>
          <path d="M20 11a8 8 0 0 0-14.3-4.9L4 8M4 4v4h4M4 13a8 8 0 0 0 14.3 4.9L20 16M20 20v-4h-4" />
        </svg>
        {busy ? "Syncing…" : failed ? "Sync failed, retry" : "Sync"}
      </button>
      {failed && !busy && <div className="error small" style={{ marginTop: 4, padding: "4px 6px", maxHeight: 90, overflow: "auto", textAlign: "left" }}>{job.result?.error}</div>}
      <div className="muted">
        {busy ? "exchanging results" : last ? `last ${fmtAgo(last)}` : "never synced"}
        {auto ? ` · auto every ${auto} min` : ""}
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------- update */

export async function restartApp(): Promise<void> {
  const r = await post("/api/app/restart");
  if (r.how === "relaunch") return; // the desktop app quits and opens the new version
  const t0 = Date.now();
  await new Promise((res) => setTimeout(res, 1200));
  while (Date.now() - t0 < 60000) {
    try {
      await get("/api/info");
      break;
    } catch {
      await new Promise((res) => setTimeout(res, 700));
    }
  }
  window.location.reload();
}

/** Sidebar: appears only when a newer sx is available (or an update is installing / waiting for a restart). */
export function UpdateButton() {
  const nav = useNavigate();
  const [early, setEarly] = useState(true); // the first check fetches in the background: look again soon, then every 30 min
  useEffect(() => {
    const t = setTimeout(() => setEarly(false), 20000);
    return () => clearTimeout(t);
  }, []);
  const [busy, setBusy] = useState(false);
  const { data } = useApi<any>("/api/app/update", busy ? 3000 : early ? 15000 : 30 * 60000);
  const job = data?.job;
  useEffect(() => setBusy(job?.status === "running"), [job?.status]);
  if (job?.status === "running") return <div className="side-action"><button className="primary" onClick={() => nav("/settings")}>Updating… ({job.step})</button></div>;
  if (job?.status === "done" && job.restart)
    return <div className="side-action"><button className="primary" onClick={restartApp}>Restart to finish update</button></div>;
  if (!data?.available) return null;
  return (
    <div className="side-action">
      <button className="primary" onClick={() => nav("/settings")} title={(data.commits ?? []).join("\n")}>
        Update available ({data.behind} new)
      </button>
    </div>
  );
}

/** Settings: version, check, install, progress and restart. */
export function UpdatePanel() {
  const [running, setRunning] = useState(false);
  const { data, reload } = useApi<any>("/api/app/update", running ? 2000 : false);
  const [err, setErr] = useState<string | null>(null);
  const job = data?.job;
  useEffect(() => {
    if (job?.status === "running") setRunning(true);
    else if (running && job) {
      setRunning(false);
      reload(); // the version numbers in the last poll may predate the finished pull
    }
  }, [job?.status]);
  useEffect(() => {
    if (!data?.fetching) return;
    const t = setTimeout(reload, 2500);
    return () => clearTimeout(t);
  }, [data?.fetching]);
  const install = async () => {
    setErr(null);
    const r = await post("/api/app/update");
    if (!r.ok) setErr(r.error);
    else setRunning(true);
    reload();
  };
  const checkNow = async () => {
    setErr(null);
    await get("/api/app/update?force=1");
    setTimeout(reload, 2500);
  };
  if (!data) return <div className="muted small">Checking…</div>;
  if (!data.supported) return <div className="muted small">Updates from the app need sx installed from a git clone ({data.reason}).</div>;
  return (
    <>
      <dl className="kv" style={{ marginBottom: 10 }}>
        <dt>Installed</dt><dd className="mono">{data.branch} @ {data.head}</dd>
        <dt>Follows</dt><dd className="mono">{data.upstream}</dd>
        <dt>Last check</dt><dd>{data.fetching ? "checking…" : data.checked ? fmtAgo(data.checked) : "–"}{data.fetch_error && <span className="error small"> · {data.fetch_error}</span>}</dd>
        <dt>Status</dt>
        <dd>{data.available ? <strong>{data.behind} new commit{data.behind === 1 ? "" : "s"}</strong> : "up to date"}{data.ahead ? <span className="muted"> · {data.ahead} local commits not on the remote</span> : null}</dd>
      </dl>
      {data.available && data.commits?.length > 0 && (
        <ul className="warn-list small mono" style={{ marginBottom: 10 }}>
          {data.commits.map((c: string) => <li key={c}>{c}</li>)}
        </ul>
      )}
      {data.reason && <div className="muted small" style={{ marginBottom: 8 }}>{data.reason}</div>}
      {err && <div className="error small" style={{ marginBottom: 8 }}>{err}</div>}
      <div className="row">
        {job?.status === "done" && job.restart ? (
          <button className="primary" onClick={restartApp}>Restart now</button>
        ) : data.available ? (
          <button className="primary" disabled={!data.can_update || job?.status === "running"} onClick={install}>
            {job?.status === "running" ? `Installing… (${job.step})` : "Download and install"}
          </button>
        ) : null}
        <button disabled={data.fetching || job?.status === "running"} onClick={checkNow}>Check now</button>
      </div>
      {(job?.warnings ?? []).map((w: string) => <div key={w} className="error small" style={{ marginTop: 8 }}>{w}</div>)}
      {job?.status === "failed" && <div className="error small" style={{ marginTop: 8 }}>Update failed: {job.error}</div>}
      {job?.status === "done" && job.restart && <div className="muted small" style={{ marginTop: 8 }}>Installed {job.head}. Restart the app to use it; runs started from the app keep running.</div>}
      {(job?.log ?? []).length > 0 && (
        <details style={{ marginTop: 8 }} open={job.status !== "done"}>
          <summary className="muted small" style={{ cursor: "pointer" }}>Log</summary>
          <pre className="log small" style={{ maxHeight: 260 }}>{job.log.join("\n")}</pre>
        </details>
      )}
      <div className="muted small" style={{ marginTop: 8 }}>
        Pulls the newest commits of the branch this sx checkout follows, reinstalls dependencies if they changed and rebuilds the UI
        {navigator.userAgent.includes("Mac") ? " and the macOS app (a few minutes)" : ""}.
      </div>
    </>
  );
}
