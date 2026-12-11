import { useState } from "react";
import { useApi } from "../api";
import { fmtNum } from "../fmt";
import { DataTable, RunLink } from "./ui";

export const SEVERITY_COLORS: Record<string, string> = { bad: "var(--red)", warn: "var(--orange)", info: "var(--gray)" };

export function SeverityChip({ s }: { s: string }) {
  return (
    <span className="chip" style={{ background: SEVERITY_COLORS[s] ?? undefined, color: "white", minWidth: 34, textAlign: "center" }}>
      {s}
    </span>
  );
}

function fmtVal(v: any): string {
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : fmtNum(v, 4);
  if (typeof v === "boolean") return String(v);
  if (v == null) return "–";
  if (Array.isArray(v)) return v.join(", ");
  if (typeof v === "object") return JSON.stringify(v);
  return String(v);
}

/** One suggested change as a compact chip: "lr ×0.5", "drop_fc +0.1", "head.1 → 479". */
function changeText(c: any): string {
  const name = c.param ?? (c.layer ? c.layer : c.knob);
  if (c.op === "mul") return `${name} ×${fmtNum(c.by, 3)}`;
  if (c.op === "add") return `${name} ${c.by >= 0 ? "+" : ""}${fmtNum(c.by, 3)}`;
  if (c.op === "set") return `${name} ${c.from != null ? `${fmtVal(c.from)} ` : ""}→ ${fmtVal(c.to)}`;
  return `${name}: ${c.op}`;
}

function Finding({ f }: { f: any }) {
  const [open, setOpen] = useState(false);
  const ev = Object.entries(f.evidence ?? {}).filter(([k]) => k !== "config_diff");
  return (
    <div style={{ padding: "8px 0", borderTop: "1px solid var(--border)" }}>
      <div className="row" style={{ alignItems: "baseline", gap: 8, cursor: "pointer" }} onClick={() => setOpen(!open)}>
        <SeverityChip s={f.severity} />
        <b>{f.title}</b>
        <span className="muted small mono">{f.detector}</span>
        <span className="muted small" style={{ marginLeft: "auto" }}>{open ? "hide evidence" : "evidence"}</span>
      </div>
      <div style={{ margin: "4px 0 0 44px" }}>{f.explanation}</div>
      {f.fix && (
        <div className="row" style={{ margin: "4px 0 0 44px", gap: 6, flexWrap: "wrap" }}>
          <span className="muted small">fix: {f.fix.text}</span>
          {f.fix.changes?.map((c: any, i: number) => (
            <span key={i} className="chip" title={c.current != null ? `now ${fmtVal(c.current)}` : undefined}>{changeText(c)}</span>
          ))}
        </div>
      )}
      {open && (
        <dl className="kv" style={{ margin: "6px 0 0 44px", fontSize: 12 }}>
          {ev.map(([k, v]) => (
            <FragmentKV key={k} k={k} v={k.endsWith("_run") || k === "best_run" ? <RunLink id={String(v)} /> : fmtVal(v)} />
          ))}
          {f.evidence?.config_diff &&
            Object.entries(f.evidence.config_diff).map(([k, d]: any) => (
              <FragmentKV key={"diff-" + k} k={`config ${k}`} v={`${fmtVal(d.this)} → ${fmtVal(d.best)}`} />
            ))}
        </dl>
      )}
    </div>
  );
}

function FragmentKV({ k, v }: { k: string; v: any }) {
  return (
    <>
      <dt className="mono">{k}</dt>
      <dd className="mono">{v}</dd>
    </>
  );
}

/** Findings of one run: issues first, notes (info) folded away. */
export function RunFindings({ runId, live }: { runId: string; live: boolean }) {
  const { data } = useApi<any>(`/api/runs/${runId}/findings`, live ? 10000 : false);
  const [showInfo, setShowInfo] = useState(false);
  if (!data) return null;
  const fs: any[] = data.findings ?? [];
  const issues = fs.filter((f) => f.severity !== "info");
  const notes = fs.filter((f) => f.severity === "info");
  const counts = ["bad", "warn", "info"].map((s) => [s, fs.filter((f) => f.severity === s).length] as const).filter(([, n]) => n);
  return (
    <div className="panel" style={{ marginBottom: 14 }}>
      <div className="row" style={{ gap: 8 }}>
        <h3 style={{ margin: 0 }}>Findings</h3>
        {counts.map(([s, n]) => (
          <span key={s} className="small" style={{ color: SEVERITY_COLORS[s] }}>{n} {s}</span>
        ))}
        {live && <span className="muted small">· preview while running</span>}
        {fs.length === 0 && <span className="muted small">nothing detected</span>}
      </div>
      {issues.map((f, i) => <Finding key={i} f={f} />)}
      {notes.length > 0 && (
        <div style={{ borderTop: issues.length ? "1px solid var(--border)" : undefined, paddingTop: 6, marginTop: issues.length ? 0 : 6 }}>
          <button className="link small" onClick={() => setShowInfo(!showInfo)}>
            {showInfo ? "hide" : "show"} {notes.length} note{notes.length > 1 ? "s" : ""}: {notes.map((f) => f.title).join(" · ")}
          </button>
          {showInfo && notes.map((f, i) => <Finding key={i} f={f} />)}
        </div>
      )}
      {data.errors && <div className="error small" style={{ marginTop: 6 }}>detector errors: {JSON.stringify(data.errors)}</div>}
    </div>
  );
}

/** Which findings recur across a sweep's trials, and whether they go with good or bad results. */
export function SweepFindings({ sweepId, live }: { sweepId: string; live: boolean }) {
  const { data } = useApi<any>(`/api/sweeps/${sweepId}/findings`, live ? 15000 : false);
  if (!data || !data.types?.length) return null;
  const better = data.mode === "max" ? "higher" : "lower";
  return (
    <div className="panel flush" style={{ marginBottom: 14 }}>
      <h2>Findings across {data.trials} trials</h2>
      <div className="muted small" style={{ padding: "0 14px 8px" }}>
        Correlation &gt; 0: trials with this finding score {better} on {data.metric}; &lt; 0: they score worse. Sorted by strength of the link.
      </div>
      <DataTable
        rows={data.types}
        rowKey={(t: any) => t.type}
        cols={[
          { key: "sev", label: "", render: (t: any) => <SeverityChip s={t.severity} /> },
          { key: "type", label: "Finding", sort: (t: any) => t.type, render: (t: any) => <span title={t.type}>{t.title}</span> },
          {
            key: "count", label: "Trials", num: true, sort: (t: any) => t.count,
            render: (t: any) => (
              <span title={t.runs.join(", ")}>
                <span style={{ display: "inline-block", width: 50, height: 6, background: "var(--panel-2)", borderRadius: 3, marginRight: 6, verticalAlign: "middle" }}>
                  <span style={{ display: "block", width: `${Math.round(100 * t.share)}%`, height: 6, background: SEVERITY_COLORS[t.severity], borderRadius: 3 }} />
                </span>
                {t.count}/{data.trials}
              </span>
            ),
          },
          { key: "with", label: "Mean with", num: true, sort: (t: any) => t.mean_with, render: (t: any) => fmtNum(t.mean_with, 4) },
          { key: "without", label: "Mean without", num: true, sort: (t: any) => t.mean_without, render: (t: any) => (t.mean_without != null ? fmtNum(t.mean_without, 4) : "–") },
          {
            key: "corr", label: "Correlation", num: true, sort: (t: any) => t.correlation,
            render: (t: any) =>
              t.correlation == null ? <span className="muted">all trials</span> : (
                <b style={{ color: t.correlation < -0.2 ? "var(--red)" : t.correlation > 0.2 ? "var(--green)" : undefined }}>{fmtNum(t.correlation, 2)}</b>
              ),
          },
          { key: "runs", label: "Example runs", render: (t: any) => <span className="row" style={{ gap: 6 }}>{t.runs.slice(0, 3).map((r: string) => <RunLink key={r} id={r} />)}</span> },
        ]}
      />
    </div>
  );
}
