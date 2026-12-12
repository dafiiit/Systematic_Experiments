import { useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { useApi } from "../api";
import { useDataset } from "../dataset";
import { fmtAgo, fmtDuration, fmtNum, runDuration } from "../fmt";
import { DataTable, ErrorBox, Info, Loading, RunLink, Status } from "../components/ui";

const STATUSES = ["running", "finished", "failed", "diverged", "oom", "crashed", "killed", "timeout", "queued"];

export default function Runs() {
  const [params, setParams] = useSearchParams();
  const [q, setQ] = useState(params.get("q") ?? "");
  const kind = params.get("kind") ?? "";
  const status = params.get("status") ?? "";
  const qs = new URLSearchParams();
  if (kind) qs.set("kind", kind);
  if (status) qs.set("status", status);
  if (params.get("sweep")) qs.set("sweep", params.get("sweep")!);
  const [ds] = useDataset();
  if (params.get("benchmark") || ds) qs.set("benchmark", params.get("benchmark") || ds);
  if (params.get("q")) qs.set("q", params.get("q")!);
  const { data, error } = useApi<any>(`/api/runs?${qs}`, 5000);
  const [sel, setSel] = useState<Set<string>>(new Set());
  const nav = useNavigate();

  const setFilter = (k: string, v: string) => {
    const p = new URLSearchParams(params);
    if (v) p.set(k, v);
    else p.delete(k);
    setParams(p);
  };

  const metricKeys = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const r of data?.runs ?? []) for (const k of Object.keys(r.metrics ?? {})) counts[k] = (counts[k] ?? 0) + 1;
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([k]) => k);
  }, [data]);
  const [metric, setMetric] = useState<string>("");
  const shownMetric = metric || "";

  const toggle = (id: string) =>
    setSel((s) => {
      const n = new Set(s);
      n.has(id) ? n.delete(id) : n.add(id);
      return n;
    });

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Runs</h1>
          <div className="sub">{data ? `${data.runs.length} runs${ds ? ` on ${ds}` : ""}` : " "}</div>
        </div>
        <div className="row">
          <button className="primary" disabled={sel.size < 2} onClick={() => nav(`/compare?runs=${[...sel].join(",")}`)}>
            Compare {sel.size > 0 ? `(${sel.size})` : ""}
          </button>
          {sel.size > 0 && (
            <button className="ghost" onClick={() => setSel(new Set())}>
              Clear
            </button>
          )}
        </div>
      </div>

      <div className="row" style={{ marginBottom: 12 }}>
        <input
          className="search"
          placeholder="Search id, name, tag, config…"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && setFilter("q", q)}
          onBlur={() => setFilter("q", q)}
        />
        <select value={kind} onChange={(e) => setFilter("kind", e.target.value)}>
          <option value="">All kinds</option>
          <option value="run">Runs</option>
          <option value="trial">Sweep trials</option>
          <option value="candidate">Candidates</option>
        </select>
        <select value={status} onChange={(e) => setFilter("status", e.target.value)}>
          <option value="">Any status</option>
          {STATUSES.map((s) => (
            <option key={s}>{s}</option>
          ))}
        </select>
        <select value={metric} onChange={(e) => setMetric(e.target.value)}>
          <option value="">Column: monitored best</option>
          {metricKeys.map((k) => (
            <option key={k} value={k}>
              Column: {k}
            </option>
          ))}
        </select>
        {(params.get("sweep") || params.get("benchmark")) && (
          <span className="chip">
            {params.get("sweep") ?? params.get("benchmark")}{" "}
            <a onClick={() => { setFilter("sweep", ""); setFilter("benchmark", ""); }} style={{ cursor: "pointer" }}>
              ×
            </a>
          </span>
        )}
      </div>

      <ErrorBox error={error} />
      {!data ? (
        <Loading />
      ) : (
        <div className="panel flush">
          <DataTable
            rows={data.runs}
            rowKey={(r: any) => r.id}
            selected={sel}
            onRowClick={(r: any) => nav(`/runs/${r.id}`)}
            initialSort={{ key: "created", dir: -1 }}
            cols={[
              {
                key: "sel",
                label: (
                  <input type="checkbox" title="Select all shown runs"
                    checked={!!data?.runs.length && data.runs.every((r: any) => sel.has(r.id))}
                    ref={(el) => { if (el) el.indeterminate = sel.size > 0 && !data?.runs.every((r: any) => sel.has(r.id)); }}
                    onClick={(e) => e.stopPropagation()}
                    onChange={(e) => setSel(e.target.checked ? new Set(data.runs.map((r: any) => r.id)) : new Set())} />
                ),
                render: (r: any) => (
                  <input type="checkbox" checked={sel.has(r.id)} onClick={(e) => e.stopPropagation()} onChange={() => toggle(r.id)} />
                ),
              },
              { key: "id", label: "Run", sort: (r: any) => r.id, render: (r: any) => <RunLink id={r.id} name={r.name} /> },
              { key: "status", label: "Status", sort: (r: any) => r.status, render: (r: any) => <Status s={r.status} /> },
              {
                key: "kind",
                label: "Kind",
                sort: (r: any) => r.kind,
                render: (r: any) => (
                  <span className="muted">
                    {r.kind}
                    {r.sweep && <> · {r.sweep}#{r.trial}</>}
                    {r.parent && <> · ↳ {r.parent}@{r.parent_step}</>}
                  </span>
                ),
              },
              { key: "bench", label: "Benchmark", sort: (r: any) => r.benchmark, render: (r: any) => <span className="muted">{r.benchmark ?? ""}</span> },
              { key: "seed", label: <>Seed<Info k="seed" /></>, num: true, sort: (r: any) => r.seed, render: (r: any) => r.seed },
              { key: "acc", label: "Device", sort: (r: any) => r.accelerator, render: (r: any) => <span className="chip">{r.accelerator ?? "–"}</span> },
              {
                key: "metric",
                label: <>{shownMetric || "Best"}<Info k={shownMetric || "final/score"} /></>,
                num: true,
                sort: (r: any) => (shownMetric ? r.metrics?.[shownMetric]?.last : r.best),
                render: (r: any) => fmtNum(shownMetric ? r.metrics?.[shownMetric]?.last : r.best),
              },
              { key: "commit", label: "Commit", render: (r: any) => <span className="mono muted">{(r.commit_sha ?? "").slice(0, 7)}{r.dirty ? "*" : ""}</span> },
              { key: "dur", label: "Duration", num: true, sort: (r: any) => runDuration(r), render: (r: any) => fmtDuration(runDuration(r)) },
              { key: "created", label: "Created", sort: (r: any) => r.created, render: (r: any) => <span className="muted nowrap">{fmtAgo(r.created)}</span> },
            ]}
          />
        </div>
      )}
    </div>
  );
}
