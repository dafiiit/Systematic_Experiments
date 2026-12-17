import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useApi } from "../api";
import { DataTable, Empty, ErrorBox, Loading } from "../components/ui";
import { fmtNum } from "../fmt";

export default function Devices() {
  const { data, error } = useApi<any>("/api/devices");
  const nav = useNavigate();
  const [sel, setSel] = useState<Set<string>>(new Set());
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
          <h1>Devices</h1>
          <div className="sub">Every machine that recorded a run or evaluation, with its measured peaks and aggregated workload. Tick two or more to compare them.</div>
        </div>
        <div className="row">
          <button className="primary" disabled={sel.size < 2} onClick={() => nav(`/devices/compare?ids=${[...sel].map(encodeURIComponent).join(",")}`)}>
            Compare {sel.size > 0 ? `(${sel.size})` : ""}
          </button>
          {sel.size > 0 && (
            <button className="ghost" onClick={() => setSel(new Set())}>
              Clear
            </button>
          )}
        </div>
      </div>
      <ErrorBox error={error} />
      {!data ? (
        <Loading />
      ) : (
        <div className="panel flush">
          <DataTable
            rows={data.devices}
            rowKey={(d: any) => d.id}
            selected={sel}
            onRowClick={(d: any) => nav(`/devices/${d.id}`)}
            empty={<Empty>No devices yet.</Empty>}
            cols={[
              {
                key: "sel",
                label: "",
                render: (d: any) => <input type="checkbox" checked={sel.has(d.id)} onClick={(e) => e.stopPropagation()} onChange={() => toggle(d.id)} />,
              },
              { key: "id", label: "Device", render: (d: any) => <strong>{d.id}</strong> },
              { key: "chip", label: "Chip", render: (d: any) => d.chip },
              { key: "class", label: "Class", render: (d: any) => <span className="chip">{d.device_class}</span> },
              { key: "mem", label: "Memory", num: true, render: (d: any) => `${d.memory_gb ?? "–"} GB` },
              { key: "gpu", label: "GPU", render: (d: any) => <span className="muted">{d.gpu?.name ?? (d.gpus ?? []).join(", ") ?? "–"} {d.gpu?.cores ? `(${d.gpu.cores} cores)` : ""}</span> },
              {
                key: "peaks",
                label: "Measured peaks",
                render: (d: any) =>
                  d.peaks ? (
                    <span className="mono small">
                      {Object.entries(d.peaks).map(([k, p]: any) => `${k}: ${fmtNum(p.gflops, 4)} GFLOP/s · ${fmtNum(p.gbps, 3)} GB/s`).join("  |  ")}
                    </span>
                  ) : (
                    <span className="muted small">run <code>sx device calibrate</code></span>
                  ),
              },
              { key: "runs", label: "Runs", num: true, render: (d: any) => d.runs },
              { key: "evals", label: "Evals", num: true, render: (d: any) => d.evals },
            ]}
          />
        </div>
      )}
    </div>
  );
}
