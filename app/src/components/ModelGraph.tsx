import { useMemo, useState } from "react";
import { fmtNum } from "../fmt";
import { Info } from "./ui";

type GNode = { id: number; kind: string; name: string; type: string; path: string; shape: number[] | null };
type View = { key: string; label: string; type: string; shape: number[] | null; group: boolean; size: number; kind: string };

const COLORS: [RegExp, string][] = [
  [/conv/i, "#4C78A8"], [/norm/i, "#54A24B"], [/relu|gelu|silu|sigmoid|tanh|act|leaky|softmax|elu/i, "#9a9a92"],
  [/pool|flatten|upsample|interpolate/i, "#72B7B2"], [/linear|dense/i, "#E45756"], [/dropout/i, "#BAB0AC"],
];
const colorOf = (v: View) => v.group ? "var(--accent)" : v.kind === "op" ? "#B279A2" : v.kind === "input" || v.kind === "output" ? "var(--text-2)" : (COLORS.find(([r]) => r.test(v.type))?.[1] ?? "#F58518");

/** Dataflow graph of one forward pass. Containers are collapsed boxes; click to open them. */
export default function ModelGraph({ graph, modules }: { graph: { nodes: GNode[]; edges: [number, number][]; truncated?: boolean }; modules: any[] }) {
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const [hover, setHover] = useState<string | null>(null);
  const typeOf = useMemo(() => Object.fromEntries(modules.map((m: any) => [m.name, m.type])), [modules]);
  const paramsOf = useMemo(() => Object.fromEntries(modules.map((m: any) => [m.name, m.params])), [modules]);

  const layout = useMemo(() => {
    // 1. map every recorded node to the box it is shown in
    const keyOf = (n: GNode): string => {
      if (n.kind === "input" || n.kind === "output") return n.kind;
      const segs = n.path ? n.path.split(".") : [];
      for (let i = 1; i <= segs.length; i++) {
        const pre = segs.slice(0, i).join(".");
        if (i < segs.length || n.kind === "op") {
          if (!expanded.has(pre)) return `g:${pre}`;
        }
      }
      return `n:${n.id}`;
    };
    const views = new Map<string, View>();
    const first = new Map<string, number>();
    for (const n of graph.nodes) {
      const k = keyOf(n);
      if (!views.has(k)) {
        first.set(k, n.id);
        if (k.startsWith("g:")) {
          const p = k.slice(2);
          views.set(k, { key: k, label: p.split(".").pop()!, type: typeOf[p] ?? "group", shape: n.shape, group: true, size: 0, kind: "group" });
        } else {
          views.set(k, { key: k, label: n.kind === "module" ? n.name.split(".").slice(-2).join(".") : n.name, type: n.type, shape: n.shape, group: false, size: 1, kind: n.kind });
        }
      }
      const v = views.get(k)!;
      if (v.group) { v.size++; v.shape = n.shape; } // a group shows its last output shape
    }
    const nodeKey = new Map(graph.nodes.map((n) => [n.id, keyOf(n)]));
    const edgeSet = new Set<string>();
    const out = new Map<string, string[]>();
    for (const [a, b] of graph.edges) {
      const ka = nodeKey.get(a)!, kb = nodeKey.get(b)!;
      if (ka === kb || edgeSet.has(`${ka}>${kb}`)) continue;
      edgeSet.add(`${ka}>${kb}`);
      (out.get(ka) ?? out.set(ka, []).get(ka)!).push(kb);
    }
    // 2. drop back edges (cycles from re-used modules) by DFS in recording order, then longest-path ranks
    const keys = [...views.keys()].sort((a, b) => first.get(a)! - first.get(b)!);
    const state = new Map<string, number>();
    const forward: [string, string][] = [];
    const back: [string, string][] = [];
    const dfs = (u: string) => {
      state.set(u, 1);
      for (const v of out.get(u) ?? []) {
        if (state.get(v) === 1) back.push([u, v]);
        else { forward.push([u, v]); if (!state.get(v)) dfs(v); }
      }
      state.set(u, 2);
    };
    for (const k of keys) if (!state.get(k)) dfs(k);
    const indeg = new Map(keys.map((k) => [k, 0]));
    const fout = new Map<string, string[]>();
    for (const [u, v] of forward) { indeg.set(v, indeg.get(v)! + 1); (fout.get(u) ?? fout.set(u, []).get(u)!).push(v); }
    const rank = new Map(keys.map((k) => [k, 0]));
    const queue = keys.filter((k) => indeg.get(k) === 0);
    while (queue.length) {
      const u = queue.shift()!;
      for (const v of fout.get(u) ?? []) {
        rank.set(v, Math.max(rank.get(v)!, rank.get(u)! + 1));
        indeg.set(v, indeg.get(v)! - 1);
        if (indeg.get(v) === 0) queue.push(v);
      }
    }
    const rows = new Map<number, string[]>();
    for (const k of keys) (rows.get(rank.get(k)!) ?? rows.set(rank.get(k)!, []).get(rank.get(k)!)!).push(k);
    const NW = 168, NH = 38, GX = 22, GY = 26;
    const widest = Math.max(...[...rows.values()].map((r) => r.length));
    const W = Math.max(widest * (NW + GX), NW + 40) + 40;
    const pos = new Map<string, { x: number; y: number }>();
    for (const [r, ks] of rows) {
      const rowW = ks.length * NW + (ks.length - 1) * GX;
      ks.forEach((k, i) => pos.set(k, { x: (W - rowW) / 2 + i * (NW + GX), y: 16 + r * (NH + GY) }));
    }
    const H = 32 + (Math.max(...rows.keys()) + 1) * (NH + GY);
    return { views, edges: [...forward, ...back], back: new Set(back.map(([u, v]) => `${u}>${v}`)), pos, W, H, NW, NH };
  }, [graph, expanded, typeOf]);

  const toggle = (p: string) => setExpanded((s) => { const n = new Set(s); n.has(p) ? n.delete(p) : n.add(p); return n; });
  const allGroups = useMemo(() => {
    const g = new Set<string>();
    for (const n of graph.nodes) {
      const segs = n.path ? n.path.split(".") : [];
      for (let i = 1; i < segs.length + (n.kind === "op" ? 1 : 0); i++) g.add(segs.slice(0, i).join("."));
    }
    return g;
  }, [graph]);
  const { views, pos, W, H, NW, NH } = layout;

  return (
    <div>
      <div className="row" style={{ gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
        <button onClick={() => setExpanded(new Set(allGroups))}>Expand all</button>
        <button onClick={() => setExpanded(new Set())}>Collapse all</button>
        <Info k="graph" />
        <span className="muted small">Click a box (blue outline) to open it.{graph.truncated ? " Graph truncated at 1500 nodes." : ""}</span>
        {[...expanded].sort().map((p) => (
          <span key={p} className="chip mono">{p} <a style={{ cursor: "pointer" }} onClick={() => toggle(p)}>×</a></span>
        ))}
      </div>
      <div style={{ overflow: "auto", maxHeight: "75vh", border: "1px solid var(--border)", borderRadius: 8, background: "var(--panel)" }}>
        <svg width={W} height={H} style={{ display: "block", margin: "0 auto" }}>
          <defs>
            <marker id="arr" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="currentColor" opacity="0.45" />
            </marker>
          </defs>
          {layout.edges.map(([u, v]) => {
            const a = pos.get(u)!, b = pos.get(v)!;
            const isBack = layout.back.has(`${u}>${v}`);
            const x1 = a.x + NW / 2, y1 = a.y + NH, x2 = b.x + NW / 2, y2 = b.y;
            const hot = hover === u || hover === v;
            const d = isBack ? `M${a.x + NW},${a.y + NH / 2} C${a.x + NW + 60},${a.y} ${b.x + NW + 60},${b.y + NH} ${b.x + NW},${b.y + NH / 2}`
              : `M${x1},${y1} C${x1},${(y1 + y2) / 2} ${x2},${(y1 + y2) / 2} ${x2},${y2 - 2}`;
            return <path key={`${u}>${v}`} d={d} fill="none" stroke="currentColor" strokeOpacity={hot ? 0.9 : 0.3} strokeWidth={hot ? 1.6 : 1}
              strokeDasharray={isBack ? "4 3" : undefined} markerEnd="url(#arr)" />;
          })}
          {[...views.values()].map((v) => {
            const p = pos.get(v.key)!;
            const c = colorOf(v);
            const path = v.group ? v.key.slice(2) : "";
            return (
              <g key={v.key} transform={`translate(${p.x},${p.y})`} style={{ cursor: v.group ? "pointer" : "default" }}
                onClick={() => v.group && toggle(path)} onMouseEnter={() => setHover(v.key)} onMouseLeave={() => setHover(null)}>
                <title>{v.group ? `${path} (${v.type}) · ${v.size} ops · ${fmtNum(paramsOf[path] ?? 0, 3)} params — click to open` : `${v.label} (${v.type})${v.shape ? ` → ${v.shape.join("×")}` : ""}`}</title>
                <rect width={NW} height={NH} rx={v.kind === "op" ? NH / 2 : 6} fill={v.group ? "var(--panel-2)" : c} fillOpacity={v.group ? 1 : 0.88}
                  stroke={v.group ? c : hover === v.key ? "var(--text)" : "none"} strokeWidth={v.group ? 1.8 : 1.2} strokeDasharray={v.group ? "0" : undefined} />
                <text x={NW / 2} y={15} textAnchor="middle" fontSize={11.5} fontWeight={600} fill={v.group ? "var(--text)" : "white"} style={{ fontFamily: "var(--mono)" }}>
                  {v.group ? "▸ " : ""}{v.label.length > 20 ? v.label.slice(0, 19) + "…" : v.label}
                </text>
                <text x={NW / 2} y={29} textAnchor="middle" fontSize={10} fill={v.group ? "var(--text-3)" : "rgba(255,255,255,0.85)"}>
                  {v.type}{v.shape ? ` · ${v.shape.join("×")}` : ""}{v.group && paramsOf[path] ? ` · ${fmtNum(paramsOf[path], 2)}p` : ""}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
