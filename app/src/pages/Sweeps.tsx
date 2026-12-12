import { useNavigate } from "react-router-dom";
import { useApi } from "../api";
import { useDataset } from "../dataset";
import { STATUS_COLORS } from "../components/Chart";
import { DataTable, Empty, ErrorBox, Loading } from "../components/ui";
import { fmtAgo } from "../fmt";
import StrategyCompare from "../components/StrategyCompare";

export default function Sweeps() {
  const [ds] = useDataset();
  const { data, error } = useApi<any>(`/api/sweeps${ds ? `?dataset=${encodeURIComponent(ds)}` : ""}`, 5000);
  const nav = useNavigate();
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Sweeps</h1>
          <div className="sub">Every trial is kept, including failures, so later work can start from what was learned.</div>
        </div>
      </div>
      <ErrorBox error={error} />
      {!data ? (
        <Loading />
      ) : (
        <>
        {[...new Set<string>(data.sweeps.filter((s: any) => s.group).map((s: any) => s.group))].map((g) => <StrategyCompare key={g} group={g} />)}
        <div className="panel flush">
          <DataTable
            rows={data.sweeps}
            rowKey={(s: any) => s.id}
            onRowClick={(s: any) => nav(`/sweeps/${s.id}`)}
            empty={<Empty>No sweeps yet. Create one with <code>sx sweep create sweep.yaml --run</code> or <code>sx.Sweep(space=…).run(train)</code>.</Empty>}
            cols={[
              { key: "name", label: "Sweep", render: (s: any) => <><strong>{s.name}</strong> <span className="mono muted">{s.id}</span></> },
              { key: "bench", label: "Dataset", render: (s: any) => <span className="muted">{s.dataset ?? s.benchmark ?? "–"}</span> },
              { key: "metric", label: "Objective", render: (s: any) => <span className="mono">{s.metric} ({s.mode})</span> },
              { key: "strategy", label: "Strategy", render: (s: any) => <span className="chip">{s.strategy}</span> },
              { key: "group", label: "Group", render: (s: any) => <span className="muted mono small" style={{ whiteSpace: "nowrap" }}>{s.group ?? "–"}</span> },
              {
                key: "progress",
                label: "Trials",
                render: (s: any) => {
                  const total = Object.values(s.counts ?? {}).reduce((a: number, b: any) => a + b, 0) as number;
                  return (
                    <div style={{ minWidth: 180 }}>
                      <div className="bar">
                        {Object.entries(s.counts ?? {}).map(([st, n]: any) => (
                          <span key={st} title={`${n} ${st}`} style={{ width: `${(100 * n) / Math.max(s.budget, total)}%`, background: STATUS_COLORS[st] ?? "gray" }} />
                        ))}
                      </div>
                      <div className="muted small">{total} / {s.budget}</div>
                    </div>
                  );
                },
              },
              { key: "params", label: "Parameters", render: (s: any) => <span className="muted small">{Object.entries(s.space ?? {}).filter(([, p]: any) => p.type !== "fixed").map(([k]) => k).join(", ")}</span> },
              { key: "status", label: "State", render: (s: any) => <span className="muted">{s.status}</span> },
              { key: "created", label: "Created", sort: (s: any) => s.created, render: (s: any) => <span className="muted">{fmtAgo(s.created)}</span> },
            ]}
          />
        </div>
        </>
      )}
    </div>
  );
}
