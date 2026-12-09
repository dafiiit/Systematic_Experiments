import { useNavigate } from "react-router-dom";
import { useApi } from "../api";
import { DataTable, Empty, ErrorBox, Loading } from "../components/ui";

export default function Benchmarks() {
  const { data, error } = useApi<any>("/api/benchmarks");
  const nav = useNavigate();
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>Benchmarks</h1>
          <div className="sub">A benchmark fixes the dataset, metric and tolerance, so results from different people and devices can be compared.</div>
        </div>
      </div>
      <ErrorBox error={error} />
      {!data ? (
        <Loading />
      ) : (
        <div className="panel flush">
          <DataTable
            rows={data.benchmarks}
            rowKey={(b: any) => b.id}
            onRowClick={(b: any) => nav(`/benchmarks/${b.id}`)}
            empty={<Empty>No benchmarks yet. <code>sx benchmark create my-task --metric val/acc --min-seeds 5 --epsilon 0.003</code></Empty>}
            cols={[
              { key: "id", label: "Benchmark", render: (b: any) => <strong>{b.id}</strong> },
              { key: "metric", label: "Metric", render: (b: any) => <span className="mono">{b.metric} ({b.mode})</span> },
              { key: "dataset", label: "Dataset", render: (b: any) => <span className="mono muted">{b.dataset ?? "–"}</span> },
              { key: "l2", label: "L2 rule", render: (b: any) => <span className="muted">≥ {b.min_seeds} seeds, 2nd platform within CI + ε={b.epsilon}</span> },
              { key: "desc", label: "Description", render: (b: any) => <span className="muted">{b.description}</span> },
            ]}
          />
        </div>
      )}
    </div>
  );
}
