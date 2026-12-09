import { useMemo } from "react";
import { useNavigate } from "react-router-dom";
import { useApi } from "../api";
import { Chart, STATUS_COLORS, theme } from "../components/Chart";
import { Empty, ErrorBox, Loading } from "../components/ui";
import { fmtNum } from "../fmt";

/** Runs that continue (resume) or re-run other runs, laid out as a forest left → right. */
export default function Lineage() {
  const { data, error } = useApi<any>("/api/lineage");
  const nav = useNavigate();
  const option = useMemo(() => {
    if (!data) return null;
    const t = theme();
    const children: Record<string, string[]> = {};
    const hasParent = new Set<string>();
    for (const e of data.edges) {
      (children[e.from] ??= []).push(e.to);
      hasParent.add(e.to);
    }
    const byId: Record<string, any> = Object.fromEntries(data.nodes.map((n: any) => [n.id, n]));
    const roots = data.nodes.filter((n: any) => !hasParent.has(n.id)).sort((a: any, b: any) => a.created - b.created);
    const pos: Record<string, [number, number]> = {};
    let row = 0;
    const place = (id: string, depth: number) => {
      if (pos[id]) return;
      pos[id] = [depth * 190, row * 56];
      const kids = (children[id] ?? []).sort((a, b) => (byId[a]?.created ?? 0) - (byId[b]?.created ?? 0));
      if (!kids.length) row++;
      kids.forEach((k) => place(k, depth + 1));
    };
    roots.forEach((r: any) => place(r.id, 0));
    return {
      animation: false,
      tooltip: {
        backgroundColor: t.panel, borderColor: t.border, textStyle: { color: t.text, fontSize: 12 },
        formatter: (p: any) => (p.dataType === "node" ? `<b>${p.data.id}</b> ${p.data.n.name ?? ""}<br/>${p.data.n.status} · best ${fmtNum(p.data.n.best)}<br/>seed ${p.data.n.seed} · ${p.data.n.accelerator ?? ""}` : p.data.label?.formatter ?? ""),
      },
      series: [{
        type: "graph", layout: "none", roam: true, symbol: "roundRect", symbolSize: [150, 34],
        // keep fixed pixel spacing instead of stretching the forest to the container
        left: 90, top: 30,
        width: Math.max(1, Math.max(...Object.values(pos).map((p) => p[0]))),
        height: Math.max(1, Math.max(...Object.values(pos).map((p) => p[1]))),
        label: { show: true, color: t.text, fontSize: 11, formatter: (p: any) => `${p.data.id}\n${p.data.n.status} · ${fmtNum(p.data.n.best, 3)}` },
        edgeSymbol: ["none", "arrow"], edgeSymbolSize: 7,
        data: Object.entries(pos).map(([id, [x, y]]) => ({
          id, name: id, x, y, n: byId[id],
          itemStyle: { color: t.panel, borderColor: STATUS_COLORS[byId[id]?.status] ?? t.border, borderWidth: 2 },
        })),
        links: data.edges.map((e: any) => ({
          source: e.from, target: e.to,
          lineStyle: { color: e.kind === "rerun" ? t.text3 : t.accent, type: e.kind === "rerun" ? "dashed" : "solid", width: 1.5, curveness: 0.1 },
          label: { show: true, formatter: e.kind === "resume" ? `@${e.step}` : "re-run", color: t.text3, fontSize: 10 },
        })),
      }],
    } as any;
  }, [data]);

  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Lineage</h1>
          <div className="sub">Solid arrows: continued from a checkpoint (<code>sx resume</code>). Dashed: re-executions (<code>sx rerun</code>). Click a run to open it.</div>
        </div>
      </div>
      <ErrorBox error={error} />
      {!data ? <Loading /> : data.edges.length === 0 ? (
        <Empty>No lineage yet. Continue a run with <code>sx resume run-0001 --step 10</code> or re-run it with <code>sx rerun run-0001</code>.</Empty>
      ) : (
        <div className="panel"><Chart option={option!} height={Math.min(900, 90 + data.nodes.length * 56)} onClick={(p: any) => p.dataType === "node" && nav(`/runs/${p.data.id}`)} /></div>
      )}
    </div>
  );
}
