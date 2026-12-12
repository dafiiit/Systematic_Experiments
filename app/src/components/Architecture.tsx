import { useState } from "react";
import { useApi } from "../api";
import { fmtNum } from "../fmt";
import { SeverityChip } from "./Findings";
import { DataTable, Info, Loading, RunLink, Seg } from "./ui";
import ModelGraph from "./ModelGraph";

const TYPE_COLORS: Record<string, string> = {
  conv: "#4C78A8", res: "#F58518", sep: "#54A24B", se: "#B279A2", pool: "#9a9a92",
  gap: "#72B7B2", flatten: "#72B7B2", fc: "#E45756",
};

function settings(b: any): string {
  const out: string[] = [];
  if (b.k && b.k !== 3) out.push(`k${b.k}`);
  if (b.s && b.s !== 1) out.push(`stride ${b.s}`);
  if (b.t === "conv") out.push(b.norm === "none" ? "no norm" : "bn");
  if (b.act) out.push(b.act);
  if (b.drop) out.push(`drop ${b.drop}`);
  if (b.t === "pool") out.push(b.kind === "avg" ? "avg" : "max");
  if (b.t === "se") out.push(`r=${b.r ?? 8}`);
  return out.join(" · ");
}

/** A run's architecture genome: one row per block with its output shape, parameters and findings. */
export default function Architecture({ runId }: { runId: string }) {
  const { data } = useApi<any>(`/api/runs/${runId}/arch`);
  if (!data) return <Loading />;
  if (!data.genome && data.modules) return <ModuleTree data={data} />;
  if (!data.genome) return <div className="muted">No architecture recorded for this run. sx records the model on its first <span className="mono">sx.checkpoint(step, model)</span>; <span className="mono">sx.log_model(model, example_input)</span> also records output shapes.</div>;
  const total = data.params || 1;
  const maxP = Math.max(...data.blocks.map((r: any) => r.params), data.out_params, 1);
  return (
    <div>
      <div className="panel" style={{ marginBottom: 14 }}>
        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
          <h3 style={{ margin: 0 }}>Architecture</h3>
          <span className="mono">{data.describe}</span>
          <span className="muted small">{fmtNum(data.params / 1e6, 3)} M parameters · config key <span className="mono">{data.key}</span>
            {data.genome.init ? ` · init ${data.genome.init}` : ""}</span>
        </div>
        {data.parent && (
          <div className="muted small" style={{ marginTop: 4 }}>
            edited from <RunLink id={data.parent.run} />: <span className="mono">{data.parent.describe}</span>
          </div>
        )}
        {data.error && <div className="error small" style={{ marginTop: 6 }}>{data.error}</div>}
        <div className="row" style={{ gap: 3, marginTop: 10, flexWrap: "wrap", alignItems: "flex-end" }}>
          {data.blocks.map((r: any) => (
            <div key={r.i} title={`${r.i}: ${r.t} → ${r.shape.join("×")}, ${r.params} params`}
              style={{ display: "flex", flexDirection: "column", alignItems: "center", minWidth: 34 }}>
              <div style={{ width: 28, height: 6 + 40 * Math.sqrt(r.params / maxP), background: TYPE_COLORS[r.t] ?? "var(--gray)", borderRadius: 3,
                outline: r.findings.some((f: any) => f.severity !== "info") ? "2px solid var(--orange)" : undefined }} />
              <span className="mono small">{r.t}</span>
              <span className="mono small muted">{r.shape[0]}</span>
            </div>
          ))}
          <div title={`output: ${data.genome.out}`} style={{ display: "flex", flexDirection: "column", alignItems: "center", minWidth: 34 }}>
            <div style={{ width: 28, height: 6 + 40 * Math.sqrt(data.out_params / maxP), background: "var(--text-2)", borderRadius: 3 }} />
            <span className="mono small">out</span>
            <span className="mono small muted">{data.genome.out}</span>
          </div>
        </div>
        <div className="muted small" style={{ marginTop: 6 }}>Bar height ∝ √parameters; an orange outline marks blocks with a finding.</div>
      </div>
      <div className="panel flush">
        <DataTable
          rows={data.blocks}
          rowKey={(r: any) => r.i}
          cols={[
            { key: "i", label: "#", num: true, render: (r: any) => r.i },
            { key: "t", label: "Block", render: (r: any) => <span className="chip" style={{ background: TYPE_COLORS[r.t], color: "white" }}>{r.t}</span> },
            { key: "c", label: "Width", num: true, render: (r: any) => r.block.c ?? "–" },
            { key: "set", label: "Settings", render: (r: any) => <span className="muted small">{settings(r.block)}</span> },
            { key: "shape", label: "Output", render: (r: any) => <span className="mono">{r.shape.join(" × ")}</span> },
            { key: "params", label: "Params", num: true, render: (r: any) => fmtNum(r.params, 3) },
            { key: "share", label: "Share", num: true, render: (r: any) => `${Math.round((100 * r.params) / total)} %` },
            {
              key: "f", label: "Findings",
              render: (r: any) => (
                <span className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                  {r.findings.map((f: any, j: number) => (
                    <span key={j} className="row" style={{ gap: 3 }} title={f.layer}><SeverityChip s={f.severity} /><span className="small">{f.title.replace(f.layer + " ", "")}</span></span>
                  ))}
                </span>
              ),
            },
          ]}
        />
      </div>
    </div>
  );
}

/** Any torch model: the module tree recorded at the first checkpoint (or with sx.log_model). */
function ModuleTree({ data }: { data: any }) {
  const maxDepth = Math.max(...data.modules.map((m: any) => m.depth));
  const [depth, setDepth] = useState<string>(String(Math.min(2, maxDepth)));
  const [view, setView] = useState<"graph" | "table">(data.graph ? "graph" : "table");
  const total = data.params || 1;
  const d = depth === "all" ? Infinity : Number(depth);
  const rows = data.modules.filter((m: any) => m.depth > 0 && m.depth <= d);
  const hasShapes = rows.some((m: any) => m.shape);
  const depthOpts = [...Array(Math.min(maxDepth, 4)).keys()].map((i) => ({ id: String(i + 1), label: `Depth ${i + 1}` }));
  return (
    <div>
      <div className="panel" style={{ marginBottom: 14 }}>
        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
          <h3 style={{ margin: 0 }}>Architecture</h3>
          <span className="mono">{data.type}</span>
          <span className="muted small">{fmtNum(data.params / 1e6, 3)} M parameters ({fmtNum(data.trainable / 1e6, 3)} M trainable)
            {data.input_shape ? ` · input ${data.input_shape.join(" × ")}` : ""} · {data.modules.length - 1} modules</span>
        </div>
        <div className="row" style={{ marginTop: 8, gap: 10 }}>
          <Seg options={[{ id: "graph", label: "Graph" }, { id: "table", label: "Table" }]} value={view} onChange={setView} />
          {view === "table" && <Seg options={[...depthOpts, { id: "all", label: "All" }]} value={depth} onChange={setDepth} />}
          {!data.graph && <span className="muted small">Graph and output shapes: call <span className="mono">sx.log_model(model, example_input)</span>.</span>}
        </div>
      </div>
      {view === "graph" && data.graph && <ModelGraph graph={data.graph} modules={data.modules} />}
      {view === "table" && <div className="panel flush">
        <DataTable
          rows={rows}
          rowKey={(r: any) => r.name}
          cols={[
            { key: "name", label: "Module", render: (r: any) => <span className="mono" style={{ paddingLeft: 14 * (r.depth - 1) }}>{r.name.split(".").pop()}<span className="muted small"> {r.depth > 1 ? r.name : ""}</span></span> },
            { key: "type", label: "Type", render: (r: any) => <span className="chip" style={{ background: r.leaf ? undefined : "transparent" }}>{r.type}</span> },
            { key: "extra", label: "Settings", render: (r: any) => <span className="muted small mono">{r.extra}</span> },
            ...(hasShapes ? [{ key: "shape", label: <>Output<Info k="output_shape" /></>, render: (r: any) => <span className="mono">{r.shape ? r.shape.join(" × ") : "–"}</span> }] : []),
            { key: "params", label: <>Params<Info k="params" /></>, num: true, sort: (r: any) => r.params, render: (r: any) => fmtNum(r.params, 3) },
            { key: "share", label: <>Share<Info k="share" /></>, num: true, sort: (r: any) => r.params, render: (r: any) => (
              <span className="row" style={{ gap: 4, justifyContent: "flex-end" }}>
                <span style={{ display: "inline-block", width: 50 * (r.params / total), height: 6, background: "#4C78A8", borderRadius: 2 }} />
                {`${Math.round((100 * r.params) / total)} %`}
              </span>) },
            { key: "f", label: "Findings", render: (r: any) => (
              <span className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                {r.findings.map((f: any, j: number) => <span key={j} className="row" style={{ gap: 3 }} title={f.layer}><SeverityChip s={f.severity} /><span className="small">{f.title}</span></span>)}
              </span>) },
          ]}
        />
      </div>}
    </div>
  );
}
