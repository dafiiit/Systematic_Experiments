import { Fragment, ReactNode, useState } from "react";
import { Link } from "react-router-dom";
import { post, put, useApi } from "../api";
import { fmtAgo, fmtNum } from "../fmt";
import { Empty, Loading, Markdown, Seg } from "./ui";

const STATUS_STYLE: Record<string, { bg: string; label: string }> = {
  established: { bg: "#2f9e5b", label: "established" },
  likely: { bg: "#4C78A8", label: "likely" },
  hypothesis: { bg: "#c99a06", label: "hypothesis" },
  refuted: { bg: "#d64545", label: "refuted" },
  open: { bg: "#8a55c7", label: "open question" },
};

function StatusChip({ s }: { s: string }) {
  const st = STATUS_STYLE[s] ?? { bg: "gray", label: s };
  return <span className="chip" style={{ background: st.bg, color: "white" }}>{st.label}</span>;
}

/** A reference: run or sweep (linked, with its status / best value), URL, arXiv id or free-text citation. */
function Ref({ r, info }: { r: string; info?: any }) {
  if (/^run-\d+(-[a-z0-9]+)?$/.test(r)) return <Link className="chip mono" to={`/runs/${r}`} title={info?.name ?? ""}>{r}{info?.best != null && <span className="muted"> · {fmtNum(info.best)}</span>}</Link>;
  if (/^sweep-\d+(-[a-z0-9]+)?$/.test(r)) return <Link className="chip mono" to={`/sweeps/${r}`}>{r}{info?.name && <span className="muted"> · {info.name}</span>}</Link>;
  const arxiv = r.match(/^arxiv:\s*(\S+)$/i);
  const url = arxiv ? `https://arxiv.org/abs/${arxiv[1]}` : /^https?:\/\//.test(r) ? r : null;
  if (url) return <a className="chip" href={url} target="_blank" rel="noreferrer" title={url}>📄 {arxiv ? `arXiv ${arxiv[1]}` : url.replace(/^https?:\/\/(www\.)?/, "").slice(0, 48)}</a>;
  return <span className="chip" title="citation">📄 {r}</span>;
}

/** Markdown with run-0123 / sweep-0004 turned into app links. */
function Body({ text }: { text: string }) {
  const linked = text.replace(/\b(run-\d{4,}(?:-[a-z0-9]{1,12})?)\b/g, "[$1](#/runs/$1)").replace(/\b(sweep-\d{4,}(?:-[a-z0-9]{1,12})?)\b/g, "[$1](#/sweeps/$1)");
  return <Markdown text={linked} />;
}

type Draft = { title: string; body: string; status: string; refs: string };
const EMPTY: Draft = { title: "", body: "", status: "hypothesis", refs: "" };

function Editor({ initial, statuses, onSave, onCancel }: { initial: Draft; statuses: string[]; onSave: (d: Draft) => Promise<void>; onCancel: () => void }) {
  const [d, setD] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  return (
    <div className="panel stack" style={{ gap: 8 }}>
      <input placeholder="What was learned (one sentence)" value={d.title} onChange={(e) => setD({ ...d, title: e.target.value })} style={{ fontWeight: 600 }} />
      <Seg options={statuses.map((s) => ({ id: s, label: STATUS_STYLE[s]?.label ?? s }))} value={d.status} onChange={(s) => setD({ ...d, status: s })} />
      <textarea rows={6} placeholder="Evidence and details (markdown). run-0123 and sweep-0004 become links." value={d.body} onChange={(e) => setD({ ...d, body: e.target.value })} />
      <input placeholder="References, comma separated: run-0211, sweep-0017, https://…, arxiv:1711.06753, Feng et al. 2018 (Wing loss)" value={d.refs} onChange={(e) => setD({ ...d, refs: e.target.value })} />
      {err && <div className="error small">{err}</div>}
      <div className="row">
        <button className="primary" disabled={busy || !d.title.trim()} onClick={async () => { setBusy(true); try { await onSave(d); } catch (e: any) { setErr(String(e?.message ?? e)); setBusy(false); } }}>Save</button>
        <button className="ghost" onClick={onCancel}>Cancel</button>
      </div>
    </div>
  );
}

const splitRefs = (s: string) => s.split(/,(?![^(]*\))/).map((x) => x.trim()).filter(Boolean);

/** Per-dataset knowledge: findings with a status and their evidence (runs, sweeps, papers). */
export default function Knowledge({ dataset }: { dataset: string }) {
  const path = `/api/datasets/${encodeURIComponent(dataset)}/knowledge`;
  const { data, reload } = useApi<any>(path);
  const [editing, setEditing] = useState<string | null>(null);
  const [filter, setFilter] = useState("all");
  if (!data) return <Loading />;
  const save = (id: string | null) => async (d: Draft) => {
    const body = { title: d.title, body: d.body, status: d.status, refs: splitRefs(d.refs) };
    if (id) await put(`${path}/${id}`, body);
    else await post(path, { ...body, author: "you" });
    setEditing(null);
    reload();
  };
  const del = async (id: string) => {
    if (!window.confirm("Delete this entry?")) return;
    await post(`${path}/${id}/delete`);
    reload();
  };
  const counts: Record<string, number> = {};
  for (const e of data.entries) counts[e.status] = (counts[e.status] ?? 0) + 1;
  const order = ["established", "likely", "hypothesis", "open", "refuted"];
  const entries = [...data.entries]
    .filter((e: any) => filter === "all" || e.status === filter)
    .sort((a: any, b: any) => order.indexOf(a.status) - order.indexOf(b.status) || b.updated - a.updated);
  const footer = (e: any): ReactNode => (
    <div className="muted small">{e.id} · {e.author ? `${e.author} · ` : ""}updated {fmtAgo(e.updated)}</div>
  );
  return (
    <div className="stack">
      <div className="row" style={{ flexWrap: "wrap", gap: 10 }}>
        <Seg options={[{ id: "all", label: `All ${data.entries.length}` }, ...order.filter((s) => counts[s]).map((s) => ({ id: s, label: `${STATUS_STYLE[s].label} ${counts[s]}` }))]} value={filter} onChange={setFilter} />
        <button className="primary" onClick={() => setEditing("new")}>Add finding</button>
        <span className="muted small">Agents can write here too: <span className="mono">sx knowledge add {dataset} --title … --status … --ref run-0123</span></span>
      </div>
      {editing === "new" && <Editor initial={EMPTY} statuses={data.statuses} onSave={save(null)} onCancel={() => setEditing(null)} />}
      {!entries.length && editing !== "new" && <Empty>Nothing recorded yet. Write down what each experiment taught you, with the runs that show it.</Empty>}
      {entries.map((e: any) => (
        <Fragment key={e.id}>
          {editing === e.id ? (
            <Editor initial={{ title: e.title, body: e.body, status: e.status, refs: e.refs.join(", ") }} statuses={data.statuses} onSave={save(e.id)} onCancel={() => setEditing(null)} />
          ) : (
            <div className="panel" style={{ borderLeft: `3px solid ${STATUS_STYLE[e.status]?.bg ?? "gray"}` }}>
              <div className="row" style={{ gap: 8, alignItems: "baseline" }}>
                <StatusChip s={e.status} />
                <strong style={{ flex: 1 }}>{e.title}</strong>
                <button className="link small" onClick={() => setEditing(e.id)}>edit</button>
                <button className="link small" onClick={() => del(e.id)}>delete</button>
              </div>
              {e.body && <div style={{ marginTop: 6 }}><Body text={e.body} /></div>}
              {e.refs.length > 0 && (
                <div className="row" style={{ gap: 6, flexWrap: "wrap", marginTop: 8 }}>
                  <span className="muted small">Evidence:</span>
                  {e.refs.map((r: string) => <Ref key={r} r={r} info={data.refs[r]} />)}
                </div>
              )}
              <div style={{ marginTop: 6 }}>{footer(e)}</div>
            </div>
          )}
        </Fragment>
      ))}
    </div>
  );
}
