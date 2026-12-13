import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { post, put, useApi } from "../api";
import { fmtAgo, fmtNum } from "../fmt";
import { Empty, Info, Loading, Markdown, RunLink, Status } from "./ui";

const STATUS_COLOR: Record<string, string> = {
  proposed: "#c99a06", queued: "#2f6fde", running: "#2f6fde", done: "#2f9e5b", failed: "#d64545", stopped: "#9a9a92", rejected: "#9a9a92",
};

function flat(o: any, prefix = ""): Record<string, any> {
  const out: Record<string, any> = {};
  for (const [k, v] of Object.entries(o ?? {})) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length) Object.assign(out, flat(v, key));
    else out[key] = v;
  }
  return out;
}
const show = (v: any) => (v === undefined ? "—" : typeof v === "string" ? v : JSON.stringify(v));
const parse = (s: string) => { try { return JSON.parse(s); } catch { return s; } };

function NewProposal({ dataset, initialBase, best, onDone }: { dataset: string; initialBase: string; best: string | null; onDone: () => void }) {
  const [title, setTitle] = useState("");
  const [why, setWhy] = useState("");
  const [base, setBase] = useState(initialBase || best || "");
  const [rows, setRows] = useState<{ k: string; v: string }[]>([{ k: "", v: "" }]);
  const [seeds, setSeeds] = useState("0");
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const { data: bc } = useApi<any>(base && /^run-\d+(-[a-z0-9]+)?$/.test(base) ? `/api/runs/${base}/config` : null);
  const baseCfg = useMemo(() => flat(bc?.config ?? {}), [bc]);
  const keys = Object.keys(baseCfg).filter((k) => k !== "seed").sort();
  const changes = Object.fromEntries(rows.filter((r) => r.k.trim()).map((r) => [r.k.trim(), parse(r.v)]));
  const save = async (run: boolean) => {
    setBusy(true);
    setErr(null);
    try {
      await post(`/api/datasets/${encodeURIComponent(dataset)}/proposals`, {
        title, why, base: base || null, changes, seeds: seeds.split(",").map((s) => parseInt(s.trim(), 10)).filter((n) => !Number.isNaN(n)), run, author: "you",
      });
      onDone();
    } catch (e: any) {
      setErr(String(e?.message ?? e));
      setBusy(false);
    }
  };
  return (
    <div className="panel stack" style={{ gap: 10 }}>
      <h3 style={{ margin: 0 }}>New proposal<Info k="proposal" /></h3>
      <input placeholder="What to try, in one line (e.g. ±25° rotation at 300 epochs)" value={title} onChange={(e) => setTitle(e.target.value)} style={{ fontWeight: 600 }} />
      <textarea rows={4} placeholder="Why: the hypothesis and what result would confirm or refute it (markdown). run-0123 links work." value={why} onChange={(e) => setWhy(e.target.value)} />
      <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
        <label className="row small muted">Start from run <input value={base} onChange={(e) => setBase(e.target.value.trim())} placeholder="run-0215" style={{ width: 110 }} className="mono" /></label>
        {best && base !== best && <button className="link small" onClick={() => setBase(best)}>use best ({best})</button>}
        {base && bc && <span className="muted small">{keys.length} config keys</span>}
        <label className="row small muted">Seeds <input value={seeds} onChange={(e) => setSeeds(e.target.value)} style={{ width: 70 }} className="mono" /></label>
      </div>
      <div>
        <div className="muted small" style={{ marginBottom: 4 }}>Changes to the base config (values as JSON: 300, 0.002, true, "l1"):</div>
        <datalist id="cfg-keys">{keys.map((k) => <option key={k} value={k} />)}</datalist>
        {rows.map((r, i) => (
          <div key={i} className="row" style={{ gap: 6, marginBottom: 4 }}>
            <input list="cfg-keys" placeholder="key" value={r.k} className="mono" style={{ width: 180 }}
              onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, k: e.target.value } : x)))} />
            <span className="muted small mono" style={{ minWidth: 90 }}>{r.k && r.k in baseCfg ? `now ${show(baseCfg[r.k])}` : r.k ? "new key" : ""} →</span>
            <input placeholder="new value" value={r.v} className="mono" style={{ width: 160 }}
              onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, v: e.target.value } : x)))} />
            <button className="link small" onClick={() => setRows(rows.length > 1 ? rows.filter((_, j) => j !== i) : [{ k: "", v: "" }])}>remove</button>
          </div>
        ))}
        <button className="link small" onClick={() => setRows([...rows, { k: "", v: "" }])}>+ add change</button>
      </div>
      {err && <div className="error small">{err}</div>}
      <div className="row">
        <button className="primary" disabled={busy || !title.trim()} onClick={() => save(true)}>Save & run</button>
        <button disabled={busy || !title.trim()} onClick={() => save(false)}>Save for later</button>
        <button className="ghost" onClick={onDone}>Cancel</button>
        <span className="muted small">Runs {seeds.split(",").filter(Boolean).length} × the dataset's training command in the background; stop it here or under Sweeps → jobs.</span>
      </div>
    </div>
  );
}

/** Experiments proposed by you (or an agent): base run + changes + reasoning; run them from here. */
export default function Proposals({ dataset, initialBase }: { dataset: string; initialBase?: string }) {
  const path = `/api/datasets/${encodeURIComponent(dataset)}/proposals`;
  const { data, reload } = useApi<any>(path, 5000);
  const { data: dr } = useApi<any>(`/api/datasets/${encodeURIComponent(dataset)}/runs?curves=0&metric=final/score`);
  const [creating, setCreating] = useState(!!initialBase);
  const [editCmd, setEditCmd] = useState<string | null>(null);
  if (!data) return <Loading />;
  const best = dr?.runs?.filter((r: any) => r.value != null).sort((a: any, b: any) => b.value - a.value)[0]?.id ?? null;
  const act = (pid: string, what: string) => async () => {
    if (what === "delete" && !window.confirm("Delete this proposal? Its runs are kept.")) return;
    if (what === "reject") await put(`${path}/${pid}`, { status: "rejected" });
    else await post(`${path}/${pid}/${what}`);
    reload();
  };
  const st = data.settings ?? {};
  return (
    <div className="stack">
      <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
        {!creating && <button className="primary" onClick={() => setCreating(true)}>New proposal</button>}
        <span className="muted small">
          Training command: {editCmd == null ? (
            <><span className="mono">{st.command ? st.command.join(" ") : "not set"}</span>{st.cwd && <span className="mono"> in {st.cwd}</span>}{st.guessed && " (guessed)"} <button className="link small" onClick={() => setEditCmd(st.command ? st.command.join(" ") : "python train.py")}>change</button></>
          ) : (
            <><input className="mono" value={editCmd} onChange={(e) => setEditCmd(e.target.value)} style={{ width: 220 }} />{" "}
              <button className="link small" onClick={async () => { await put(`/api/datasets/${encodeURIComponent(dataset)}/proposal-settings`, { command: editCmd, cwd: st.cwd }); setEditCmd(null); reload(); }}>save</button></>
          )}
        </span>
      </div>
      {creating && <NewProposal dataset={dataset} initialBase={initialBase ?? ""} best={best} onDone={() => { setCreating(false); reload(); }} />}
      {!data.proposals.length && !creating && <Empty>No proposals yet. Write down what to try next and why; run it from here and the result is checked against your reasoning.</Empty>}
      {[...data.proposals].reverse().map((p: any) => {
        const res = data.results[p.id] ?? { runs: [] };
        return (
          <div key={p.id} className="panel" style={{ borderLeft: `3px solid ${STATUS_COLOR[p.status] ?? "gray"}` }}>
            <div className="row" style={{ gap: 8, alignItems: "baseline", flexWrap: "wrap" }}>
              <span className="chip" style={{ background: STATUS_COLOR[p.status], color: "white" }}>{p.status}</span>
              <strong style={{ flex: 1 }}>{p.title}</strong>
              {["proposed", "stopped", "failed", "rejected"].includes(p.status) && <button className="primary" onClick={act(p.id, "run")}>Run</button>}
              {["running", "queued"].includes(p.status) && <button onClick={act(p.id, "stop")}>Stop</button>}
              {p.status === "proposed" && <button className="link small" onClick={act(p.id, "reject")}>reject</button>}
              <button className="link small" onClick={act(p.id, "delete")}>delete</button>
            </div>
            <div className="row small" style={{ gap: 6, flexWrap: "wrap", marginTop: 6 }}>
              <span className="muted">from</span>{p.base ? <RunLink id={p.base} /> : <span className="muted">defaults</span>}
              {res.base_value != null && <span className="muted">({fmtNum(res.base_value)})</span>}
              {Object.entries(p.changes ?? {}).map(([k, v]) => <span key={k} className="chip mono">{k} = {show(v)}</span>)}
              <span className="muted">· seeds {p.seeds.join(", ")} · {p.author} · {fmtAgo(p.created)}</span>
            </div>
            {p.why && <div style={{ marginTop: 6 }}><Markdown text={p.why.replace(/\b(run-\d{4,}(?:-[a-z0-9]{1,12})?)\b/g, "[$1](#/runs/$1)")} /></div>}
            {res.runs.length > 0 && (
              <div className="row small" style={{ gap: 10, flexWrap: "wrap", marginTop: 6 }}>
                <span className="muted">Result:</span>
                {res.runs.map((r: any) => (
                  <span key={r.id} className="row" style={{ gap: 4 }}>
                    <Link to={`/runs/${r.id}`} className="mono">{r.id}</Link><Status s={r.status} />
                    {r.value != null && <strong>{fmtNum(r.value)}</strong>}
                    {r.value != null && res.base_value != null && (
                      <span style={{ color: r.value >= res.base_value ? "#2f9e5b" : "#d64545" }}>
                        {r.value >= res.base_value ? "+" : ""}{fmtNum((100 * (r.value - res.base_value)) / Math.abs(res.base_value), 3)} % vs base
                      </span>
                    )}
                  </span>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
