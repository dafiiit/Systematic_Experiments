import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { post, put, useApi } from "../api";
import { base, Chart, lineOption, PALETTE, theme } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Level, LEVEL_TEXT, Loading, Info, Markdown, RunLink, Seg, Status, Tabs } from "../components/ui";
import { fmtBytes, fmtDate, fmtDuration, fmtNum, runDuration } from "../fmt";
import Layers from "../components/Layers";
import { RunFindings } from "../components/Findings";
import Architecture from "../components/Architecture";
import Samples from "../components/Samples";
import Histograms from "../components/Histograms";
import { improvementRate, TONE_COLOR, trend } from "../trend";

type Tab = "metrics" | "hist" | "samples" | "arch" | "layers" | "config" | "checkpoints" | "evals" | "notes" | "output" | "code" | "env" | "manifest";

export default function RunDetail() {
  const { id } = useParams();
  const [tab, setTab] = useState<Tab>("metrics");
  const { data, error, reload } = useApi<any>(`/api/runs/${id}`, 4000);
  const live = data?.manifest?.status === "running";

  if (error) return <div className="page"><ErrorBox error={error} /></div>;
  if (!data) return <Loading />;
  const m = data.manifest;
  const hw = m.hardware ?? {};
  const code = m.code ?? {};
  const best = m.outcome?.best;
  const err = m.outcome?.error;

  return (
    <div className="page">
      <div className="crumbs">
        <Link to="/runs">Runs</Link> / {m.sweep && <><Link to={`/sweeps/${m.sweep.id}`}>{m.sweep.id}</Link> / </>}
        {m.id}
      </div>
      <div className="page-head">
        <div>
          <div className="row">
            <h1>{m.name ?? m.id}</h1>
            {m.name && <span className="mono muted">{m.id}</span>}
            <Status s={m.status} />
            {data.verification && <Level l={data.verification.level} />}
          </div>
          <div className="sub row">
            <span>{m.kind}</span>·<span>{fmtDate(m.created)}</span>·<span>{fmtDuration(runDuration(m))}</span>
            {m.tags?.map((t: string) => <span key={t} className="tag">{t}</span>)}
            {m.benchmark && <Link to={`/benchmarks/${m.benchmark}?tab=proposals&base=${m.id}`} className="small">Propose a change from this run →</Link>}
          </div>
        </div>
        {best && (
          <div className="right">
            <div className="muted small mono">{best.metric} ({best.mode})</div>
            <div style={{ fontSize: 26, fontWeight: 650, fontVariantNumeric: "tabular-nums" }}>{fmtNum(best.value)}</div>
            <div className="muted small">at step {best.step}</div>
          </div>
        )}
      </div>

      {err && (
        <div className="error" style={{ marginBottom: 14 }}>
          <strong>{err.type}</strong>: {err.message}
          {err.traceback && <details><summary>Traceback</summary><pre className="log">{err.traceback}</pre></details>}
          {err.output_tail && <details><summary>Last output</summary><pre className="log">{err.output_tail}</pre></details>}
        </div>
      )}

      {m.proposal && <Proposal p={m.proposal} actual={best?.value} />}
      {m.status !== "queued" && <RunFindings runId={m.id} live={live} />}

      <div className="grid g3" style={{ marginBottom: 16 }}>
        <div className="panel">
          <h3>Provenance</h3>
          <dl className="kv">
            <dt>Commit</dt>
            <dd className="mono">
              {code.commit ? code.commit.slice(0, 12) : "not a git repo"}
              {code.dirty && <span className="tag" style={{ marginLeft: 6 }} title="uncommitted changes were stored as a diff">dirty + diff</span>}
            </dd>
            <dt>Entry</dt>
            <dd className="mono">{code.entrypoint_rel ?? code.entrypoint ?? "–"}</dd>
            <dt>Seed</dt>
            <dd className="mono">{m.randomness?.seed} {m.randomness?.deterministic ? "(deterministic)" : ""}</dd>
            {m.parent && (<><dt>Continues</dt><dd><RunLink id={m.parent.run} /> @ step {m.parent.step}</dd></>)}
            {m.rerun_of && (<><dt>Re-run of</dt><dd><RunLink id={m.rerun_of} /></dd></>)}
            {m.sweep && (<><dt>Sweep</dt><dd><Link to={`/sweeps/${m.sweep.id}`}>{m.sweep.id}</Link> trial {m.sweep.trial}</dd></>)}
            {Object.entries(m.data ?? {}).map(([k, d]: any) => (
              <FragmentKV key={k} k={`Data: ${k}`} v={<span className="mono" title={d.ref}>{(d.hash ?? d.ref ?? "").slice(0, 22)}</span>} />
            ))}
          </dl>
        </div>
        <div className="panel">
          <h3>Hardware</h3>
          <dl className="kv">
            <dt>Device</dt>
            <dd><Link to={`/devices/${hw.device}`}>{hw.device}</Link></dd>
            <dt>Chip</dt>
            <dd>{hw.chip} {hw.memory_gb ? `· ${hw.memory_gb} GB` : ""}</dd>
            <dt>Accelerator</dt>
            <dd><span className="chip">{hw.accelerator ?? "not recorded"}</span></dd>
            <dt>Python</dt>
            <dd className="mono">{m.env?.python} · {Object.entries(m.env?.framework ?? {}).map(([k, v]) => `${k} ${v}`).join(", ")}</dd>
            <dt>Benchmark</dt>
            <dd>{m.benchmark ? <Link to={`/benchmarks/${m.benchmark}`}>{m.benchmark}</Link> : "–"}</dd>
          </dl>
        </div>
        <Verification v={data.verification} benchmark={m.benchmark} />
      </div>

      <Tabs<Tab>
        value={tab}
        onChange={setTab}
        tabs={[
          { id: "metrics", label: "Metrics", count: data.metric_keys.length },
          { id: "hist", label: "Histograms", hidden: !m.files?.histograms },
          { id: "samples", label: "Samples", hidden: !m.files?.samples },
          { id: "arch", label: "Architecture", hidden: !m.files?.arch },
          { id: "layers", label: "Layers", hidden: !m.files?.layers },
          { id: "config", label: "Config" },
          { id: "checkpoints", label: "Checkpoints", count: m.checkpoints?.filter((c: any) => c.kept !== false).length },
          { id: "evals", label: "Evals", count: data.evals.length },
          { id: "notes", label: "Notes" },
          { id: "output", label: "Output", hidden: !data.has_output },
          { id: "code", label: "Code diff", hidden: !data.has_diff },
          { id: "env", label: "Environment" },
          { id: "manifest", label: "Manifest" },
        ]}
      />
      {tab === "metrics" && <Metrics runId={m.id} live={live} />}
      {tab === "hist" && <Histograms runId={m.id} live={live} />}
      {tab === "samples" && <Samples runId={m.id} />}
      {tab === "arch" && <Architecture runId={m.id} />}
      {tab === "layers" && <Layers runId={m.id} live={live} />}
      {tab === "config" && <ConfigView config={m.config} />}
      {tab === "checkpoints" && <Checkpoints m={m} reload={reload} children={data.children} />}
      {tab === "evals" && <EvalsTable evals={data.evals} />}
      {tab === "notes" && <Notes runId={m.id} initial={data.notes} />}
      {tab === "output" && <Output runId={m.id} live={live} />}
      {tab === "code" && <CodeDiff runId={m.id} />}
      {tab === "env" && <Env m={m} />}
      {tab === "manifest" && <pre className="log">{JSON.stringify(m, null, 2)}</pre>}

      {(data.children.length > 0 || data.reruns.length > 0) && (
        <div className="panel" style={{ marginTop: 16 }}>
          <h2>Descendants</h2>
          {data.children.map((c: any) => (
            <div key={c.id}>↳ <RunLink id={c.id} name={c.name} /> continued from step {c.parent_step} · <Status s={c.status} /></div>
          ))}
          {data.reruns.map((c: any) => (
            <div key={c.id}>⟲ <RunLink id={c.id} name={c.name} /> re-run (seed {c.seed}) · <Status s={c.status} /> best {fmtNum(c.best)}</div>
          ))}
        </div>
      )}
    </div>
  );
}

function FragmentKV({ k, v }: { k: string; v: any }) {
  return (
    <>
      <dt>{k}</dt>
      <dd>{v}</dd>
    </>
  );
}

function Verification({ v, benchmark }: { v: any; benchmark?: string }) {
  if (!benchmark) {
    return (
      <div className="panel">
        <h3>Reproducibility</h3>
        <div className="muted">Attach a benchmark (<code>sx.init(benchmark=…)</code>) to verify this experiment across seeds and devices.</div>
      </div>
    );
  }
  if (!v) return <div className="panel"><h3>Reproducibility</h3><div className="muted">Unknown benchmark {benchmark}.</div></div>;
  return (
    <div className="panel">
      <div className="panel-head">
        <h3 style={{ margin: 0 }}>Reproducibility</h3>
        <Level l={v.level} />
      </div>
      <div className="muted small" style={{ marginBottom: 8 }}>{LEVEL_TEXT[v.level]}</div>
      <table>
        <tbody>
          {Object.entries(v.platforms).map(([p, s]: any) => (
            <tr key={p}>
              <td className="mono small">{p}{p === v.primary ? " ★" : ""}</td>
              <td className="num">{fmtNum(s.mean)} ± {fmtNum(s.std, 2)}</td>
              <td className="num muted">n={s.n}</td>
              <td>{p in (v.agreement ?? {}) ? (v.agreement[p] ? "✓" : "✗") : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {v.todo?.length > 0 && (
        <ul className="warn-list small" style={{ marginTop: 8 }}>
          {v.todo.map((t: string) => <li key={t}>{t}</li>)}
        </ul>
      )}
    </div>
  );
}

function groupKeys(keys: string[]) {
  const groups: Record<string, string[]> = {};
  for (const k of keys) {
    const g = k.includes("/") ? k.split("/")[0] : "metrics";
    (groups[g] ??= []).push(k);
  }
  return groups;
}

export function Metrics({ runId, live }: { runId: string; live: boolean }) {
  const { data } = useApi<any>(`/api/runs/${runId}/metrics?max_points=800`, live ? 3000 : false);
  const [smoothing, setSmoothing] = useState(0);
  const [logY, setLogY] = useState(false);
  const [view, setView] = useState<"value" | "rate">("value");
  const series = data?.series ?? {};
  const keys = Object.keys(series).sort();
  if (!data) return <Loading />;
  if (!keys.length) return <Empty>No metrics logged yet. Use <code>sx.log({"{"}"loss": loss{"}"}, step=step)</code>.</Empty>;
  // in the rate view, metrics logged once or a few times (final/*) have no derivative: leave them out
  const groups = groupKeys(view === "rate" ? keys.filter((k) => series[k].length >= 4) : keys);
  return (
    <div className="stack">
      <div className="row">
        <Seg options={[{ id: "value", label: "Values" }, { id: "rate", label: "Improvement rate" }]} value={view} onChange={setView} /><Info k="rate" />
        {view === "rate" && <span className="muted small">% change per 10 % of the run (trailing window); above 0 = still getting better</span>}
        <label className="row small muted">
          Smoothing
          <input type="range" min={0} max={0.99} step={0.01} value={smoothing} onChange={(e) => setSmoothing(Number(e.target.value))} />
          <span className="mono">{smoothing.toFixed(2)}</span>
        </label>
        <Info k="smoothing" />
        <label className="row small muted">
          <input type="checkbox" checked={logY} onChange={(e) => setLogY(e.target.checked)} /> log y
        </label>
        <Info k="logy" />
        {live && <span className="badge s-running"><span className="dot" />live</span>}
      </div>
      {Object.entries(groups).map(([g, all]) => {
        // a metric logged once (final/*, per-class results) is a number, not a curve
        const ks = all.filter((k) => series[k].length > 1);
        const singles = all.filter((k) => series[k].length === 1);
        return (
        <div key={g}>
          <h3>{g}</h3>
          {singles.length > 0 && (singles.length >= 6 ? <ValueBars group={g} keys={singles} series={series} /> : <ValueTiles keys={singles} series={series} />)}
          {ks.length > 0 && <div className="chart-grid">
            {ks.map((k) => {
              const pts = series[k].map((p: any) => [p[0], p[1]]) as [number, number][];
              const last = pts.length ? pts[pts.length - 1][1] : null;
              const tr = trend(pts, k);
              const rate = view === "rate" ? improvementRate(pts, k) : [];
              const opt: any = view === "rate"
                ? lineOption([{ name: `${k} rate`, points: rate }], { smoothing, xName: "step" })
                : lineOption([{ name: k, points: pts }], { smoothing, logY: logY && pts.every((p: any) => p[1] > 0), xName: "step" });
              if (view === "rate" && opt.series?.length) {
                opt.series[opt.series.length - 1].markLine = { silent: true, symbol: "none", lineStyle: { color: "#9a9a92", type: "dashed" }, data: [{ yAxis: 0 }] };
              }
              return (
                <div key={k} className="panel">
                  <div className="chart-title">
                    <span style={{ color: "var(--text)" }}>{k}<Info k={k} /></span>
                    <span>last {fmtNum(last)}</span>
                  </div>
                  {tr && <div className="small" style={{ color: TONE_COLOR[tr.tone], marginTop: -4, marginBottom: 2 }}>{tr.label}<Info k="trend" /></div>}
                  {view === "rate" && !rate.length ? <Empty>Too few points.</Empty> : <Chart height={190} option={opt} />}
                </div>
              );
            })}
          </div>}
        </div>
        );
      })}
    </div>
  );
}

/** A few single values (e.g. final/*): one tile each. */
function ValueTiles({ keys, series }: { keys: string[]; series: Record<string, any[]> }) {
  return (
    <div className="value-tiles">
      {keys.map((k) => {
        const [step, v] = series[k][0];
        return (
          <div key={k} className="panel stat">
            <div className="label mono">{k}<Info k={k} /></div>
            <div className="value">{fmtNum(v)}</div>
            <div className="hint">at step {step}</div>
          </div>
        );
      })}
    </div>
  );
}

/** Many single values of one kind (per class / per keypoint): one sorted bar chart. */
function ValueBars({ group, keys, series }: { group: string; keys: string[]; series: Record<string, any[]> }) {
  const rows = keys.map((k) => ({ k, name: k.slice(group.length + 1) || k, v: series[k][0][1] as number })).sort((a, b) => a.v - b.v);
  const vals = rows.map((r) => r.v);
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const option = useMemo(() => {
    const b = base();
    const t = theme();
    return {
      ...b,
      grid: { left: 8, right: 56, top: 8, bottom: 8, containLabel: true },
      tooltip: { ...(b.tooltip as any), trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v: any) => fmtNum(v, 4) },
      xAxis: { ...(b.xAxis as any), type: "value", min: Math.min(0, ...vals), max: Math.max(...vals) <= 1 && Math.min(...vals) >= 0 ? 1 : undefined },
      yAxis: { ...(b.yAxis as any), type: "category", data: rows.map((r) => r.name), axisLabel: { ...(b.yAxis as any).axisLabel, fontFamily: "var(--mono)" } },
      series: [{
        type: "bar", data: rows.map((r) => r.v), barMaxWidth: 14, itemStyle: { color: PALETTE[0] },
        label: { show: true, position: "right", color: t.text2, fontSize: 11, formatter: (p: any) => fmtNum(p.value, 3) },
        markLine: { silent: true, symbol: "none", lineStyle: { color: t.text3, type: "dashed" }, label: { color: t.text3, formatter: `mean ${fmtNum(mean, 3)}` }, data: [{ xAxis: mean }] },
      }],
    } as any;
  }, [keys, series]);
  return (
    <div className="panel" style={{ maxWidth: 760 }}>
      <div className="chart-title">
        <span style={{ color: "var(--text)" }}>{group}/* · {rows.length} values, sorted</span>
        <span>min {fmtNum(vals[0], 3)} · mean {fmtNum(mean, 3)} · max {fmtNum(vals[vals.length - 1], 3)}</span>
      </div>
      <Chart height={24 + rows.length * 20} option={option} />
    </div>
  );
}

function flatten(o: any, prefix = ""): [string, any][] {
  if (o === null || typeof o !== "object" || Array.isArray(o)) return [[prefix, o]];
  const out: [string, any][] = [];
  for (const [k, v] of Object.entries(o)) {
    const key = prefix ? `${prefix}.${k}` : k;
    if (v && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length) out.push(...flatten(v, key));
    else out.push([key, v]);
  }
  return out;
}

function ConfigView({ config }: { config: any }) {
  const rows = flatten(config ?? {});
  return (
    <div className="panel flush" style={{ maxWidth: 720 }}>
      <table>
        <tbody>
          {rows.map(([k, v]) => (
            <tr key={k}>
              <td className="mono muted">{k}</td>
              <td className="mono">{typeof v === "number" ? fmtNum(v, 6) : JSON.stringify(v)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Checkpoints({ m, reload, children }: { m: any; reload: () => void; children: any[] }) {
  const cks = [...(m.checkpoints ?? [])].sort((a, b) => b.step - a.step);
  const resumedAt = new Set(children.map((c: any) => c.parent_step));
  if (!cks.length) return <Empty>No checkpoints. Save resumable state with <code>sx.checkpoint(step, model, optimizer)</code>.</Empty>;
  const togglePin = async (step: number, pinned: boolean) => {
    await post(`/api/runs/${m.id}/pin`, { step, pinned });
    reload();
  };
  return (
    <div className="stack">
      <div className="note small">
        Retention: keep last {m.retention?.keep_last ?? 2}
        {m.retention?.keep_every ? `, every ${m.retention.keep_every}` : ""}
        {m.retention?.keep_best !== false ? ", best" : ""}; checkpoints that another run continued from, that were evaluated, or that are pinned are never deleted.
        Continue from one with <code>sx resume {m.id} --step N</code>.
      </div>
      <div className="panel flush">
        <DataTable
          rows={cks}
          rowKey={(c: any) => String(c.step)}
          cols={[
            { key: "step", label: "Step", num: true, render: (c: any) => c.step },
            { key: "state", label: "State", render: (c: any) => (c.kept === false ? <span className="muted">deleted by retention</span> : <span className="badge s-finished">on disk</span>) },
            { key: "metric", label: m.monitor?.metric ?? "metric", num: true, render: (c: any) => fmtNum(c.metric) },
            { key: "size", label: "Size", num: true, render: (c: any) => fmtBytes(c.size) },
            { key: "why", label: "", render: (c: any) => <span className="muted small">{resumedAt.has(c.step) ? "continued by a child run" : ""}</span> },
            {
              key: "pin",
              label: "",
              render: (c: any) =>
                c.kept !== false && (
                  <button className="ghost" onClick={() => togglePin(c.step, !c.pinned)}>
                    {c.pinned ? "📌 pinned" : "pin"}
                  </button>
                ),
            },
          ]}
        />
      </div>
    </div>
  );
}

export function EvalsTable({ evals }: { evals: any[] }) {
  if (!evals.length) return <Empty>No evaluations. Measure quality and speed with <code>sx.evaluate(model, example_input, quality=…)</code>.</Empty>;
  const qkeys = [...new Set(evals.flatMap((e) => Object.keys(e.quality ?? {})))];
  return (
    <div className="panel flush">
      <DataTable
        rows={evals}
        rowKey={(e: any) => e.id}
        cols={[
          { key: "id", label: "Eval", render: (e: any) => <span className="mono">{e.id}</span> },
          { key: "rt", label: "Runtime", render: (e: any) => <span className="chip">{e.runtime?.name} / {e.runtime?.accelerator}</span> },
          { key: "dev", label: "Device", render: (e: any) => <Link to={`/devices/${e.device}`}>{e.device}</Link> },
          ...qkeys.map((k) => ({ key: `q-${k}`, label: k, num: true, sort: (e: any) => e.quality?.[k], render: (e: any) => fmtNum(e.quality?.[k]) })),
          { key: "p50", label: "p50 ms", num: true, sort: (e: any) => e.speed?.latency_ms_p50, render: (e: any) => fmtNum(e.speed?.latency_ms_p50, 3) },
          { key: "p95", label: "p95 ms", num: true, render: (e: any) => fmtNum(e.speed?.latency_ms_p95, 3) },
          { key: "thr", label: "Throughput/s", num: true, render: (e: any) => fmtNum(e.speed?.throughput_per_s, 4) },
          { key: "mem", label: "Peak MB", num: true, render: (e: any) => fmtNum(e.memory?.peak_mb, 4) },
          {
            key: "energy",
            label: "mJ / inf.",
            num: true,
            sort: (e: any) => e.energy?.j_per_inference,
            render: (e: any) =>
              e.energy?.j_per_inference != null ? (
                <span title={`${fmtNum(e.energy.avg_power_w, 3)} W under load, ${fmtNum(e.energy.idle_power_w, 3)} W idle (${e.energy.backend}); total incl. idle ${fmtNum(e.energy.j_per_inference_total * 1000, 3)} mJ`}>
                  {fmtNum(e.energy.j_per_inference * 1000, 3)}
                </span>
              ) : (
                <span className="muted" title={e.energy?.note ?? ""}>–</span>
              ),
          },
          { key: "cond", label: "Conditions", render: (e: any) => <span className="muted small">{e.conditions?.start?.power ?? ""} {e.conditions?.start?.thermal ?? ""}</span> },
          { key: "prof", label: "Profile", render: (e: any) => (e.profile ? <Link to={`/devices/${e.device}?profile=${e.profile}`}>{e.profile}</Link> : "") },
        ]}
      />
    </div>
  );
}

function Notes({ runId, initial }: { runId: string; initial: string }) {
  const [text, setText] = useState(initial);
  const [editing, setEditing] = useState(!initial);
  const [saved, setSaved] = useState(true);
  useEffect(() => setText(initial), [initial]);
  const save = async () => {
    await put(`/api/runs/${runId}/notes`, { text });
    setSaved(true);
    setEditing(false);
  };
  return (
    <div className="panel">
      <div className="panel-head">
        <h2>Notes</h2>
        <div className="row">
          {editing ? (
            <button className="primary" onClick={save} disabled={saved && !!initial}>Save</button>
          ) : (
            <button onClick={() => setEditing(true)}>Edit</button>
          )}
        </div>
      </div>
      {editing ? (
        <textarea rows={14} value={text} placeholder="What did you try, what did you learn? (markdown)" onChange={(e) => { setText(e.target.value); setSaved(false); }} />
      ) : text ? (
        <Markdown text={text} />
      ) : (
        <Empty>No notes.</Empty>
      )}
    </div>
  );
}

function Output({ runId, live }: { runId: string; live: boolean }) {
  const { data } = useApi<any>(`/api/runs/${runId}/output`, live ? 2000 : false);
  return <pre className="log">{data?.truncated ? "…\n" : ""}{data?.text ?? "…"}</pre>;
}

function CodeDiff({ runId }: { runId: string }) {
  const { data } = useApi<any>(`/api/runs/${runId}/diff`);
  const lines = useMemo(() => (data?.text ?? "").split("\n"), [data]);
  return (
    <pre className="log">
      {lines.map((l: string, i: number) => (
        <div key={i} style={{ color: l.startsWith("+") && !l.startsWith("+++") ? "var(--green)" : l.startsWith("-") && !l.startsWith("---") ? "var(--red)" : l.startsWith("@@") ? "var(--accent)" : undefined }}>
          {l || " "}
        </div>
      ))}
    </pre>
  );
}

function Env({ m }: { m: any }) {
  const [q, setQ] = useState("");
  const pkgs = Object.entries(m.env?.packages ?? {}).filter(([k]) => k.includes(q.toLowerCase()));
  return (
    <div className="grid g2">
      <div className="panel">
        <h2>Interpreter & command</h2>
        <dl className="kv">
          <dt>Python</dt><dd className="mono">{m.env?.python} ({m.env?.implementation})</dd>
          <dt>Executable</dt><dd className="mono">{m.env?.executable}</dd>
          <dt>Platform</dt><dd className="mono">{m.env?.platform}</dd>
          <dt>Command</dt><dd className="mono">{(m.command?.exec ?? m.command?.argv ?? []).join(" ")}</dd>
          <dt>Working dir</dt><dd className="mono">{m.command?.cwd}</dd>
          <dt>Lockfiles</dt><dd className="mono">{(m.env?.lockfiles ?? []).map((l: any) => l.file).join(", ") || "–"}</dd>
          <dt>Env vars</dt><dd className="mono">{Object.entries(m.env?.env_vars ?? {}).map(([k, v]) => `${k}=${v}`).join(" ") || "–"}</dd>
        </dl>
        <h2 style={{ marginTop: 16 }}>Hardware</h2>
        <pre className="log">{JSON.stringify(m.hardware, null, 2)}</pre>
      </div>
      <div className="panel">
        <div className="panel-head">
          <h2>Packages ({Object.keys(m.env?.packages ?? {}).length})</h2>
          <input placeholder="filter" value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        <div style={{ maxHeight: 520, overflowY: "auto" }}>
          <table>
            <tbody>
              {pkgs.map(([k, v]) => (
                <tr key={k}><td className="mono">{k}</td><td className="mono muted">{String(v)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

function Proposal({ p, actual }: { p: any; actual?: number }) {
  return (
    <div className="panel" style={{ marginBottom: 14 }}>
      <div className="row">
        <h3 style={{ margin: 0 }}>Why this experiment</h3>
        <span className="chip">{p.method}</span>
        {p.pred_mean != null && (
          <span className="muted small">
            predicted <b>{fmtNum(p.pred_mean, 4)}</b> ({fmtNum(p.pred_low, 4)} – {fmtNum(p.pred_high, 4)}){actual != null && <> · actual <b>{fmtNum(actual, 4)}</b></>}
            {p.best_so_far != null && <> · best so far {fmtNum(p.best_so_far, 4)}</>}
          </span>
        )}
        {p.history_size != null && <span className="muted small">· knew {p.history_size} earlier trials</span>}
      </div>
      <div style={{ marginTop: 6 }}>
        {p.changes?.length ? (
          <ul style={{ margin: "4px 0 0 18px", padding: 0 }}>
            {p.base_trial && <li className="muted">starting from <RunLink id={p.base_trial} /> ({fmtNum(p.base_objective, 4)})</li>}
            {p.changes.map((c: string, i: number) => <li key={i}>{c}</li>)}
          </ul>
        ) : (
          <span className="muted">{p.explanation}</span>
        )}
      </div>
      {p.relevance && (
        <div className="muted small" style={{ marginTop: 6 }}>
          what the model thinks matters: {Object.entries(p.relevance).slice(0, 5).map(([k, v]: any) => `${k} ${Math.round(v * 100)} %`).join(" · ")}
        </div>
      )}
    </div>
  );
}
