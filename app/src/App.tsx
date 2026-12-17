import { HashRouter, NavLink, Route, Routes } from "react-router-dom";
import { isTauri, post, useApi } from "./api";
import { setDataset, useDataset } from "./dataset";
import BenchmarkDetail from "./pages/BenchmarkDetail";
import Benchmarks from "./pages/Benchmarks";
import Compare from "./pages/Compare";
import { SyncButton, UpdateButton } from "./components/AppActions";
import DeviceCompare from "./pages/DeviceCompare";
import DeviceDetail from "./pages/DeviceDetail";
import Devices from "./pages/Devices";
import Lineage from "./pages/Lineage";
import Overview from "./pages/Overview";
import RunDetail from "./pages/RunDetail";
import Runs from "./pages/Runs";
import Settings from "./pages/Settings";
import SweepDetail from "./pages/SweepDetail";
import Sweeps from "./pages/Sweeps";

const I = {
  home: "M3 10.5 12 3l9 7.5V21h-6v-6H9v6H3z",
  runs: "M4 6h16M4 12h16M4 18h10",
  sweep: "M4 20V10M10 20V4M16 20v-7M22 20H2",
  bench: "M8 21h8M12 17v4M7 4h10v5a5 5 0 0 1-10 0zM17 6h3v2a3 3 0 0 1-3 3M7 6H4v2a3 3 0 0 0 3 3",
  device: "M5 4h14v12H5zM2 20h20M9 16v4M15 16v4",
  lineage: "M6 3v12M18 9a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM6 21a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM18 9a9 9 0 0 1-9 9",
  settings: "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z",
};

function Icon({ d }: { d: string }) {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d={d} />
    </svg>
  );
}

/** "…/i2dl-ex10/.sx" → "i2dl-ex10" */
const wsName = (w: string) => w.replace(/\/\.sx\/?$/, "").split("/").pop() || w;

async function switchWorkspace(path: string) {
  await post("/api/workspace", { path });
  setDataset(""); // datasets belong to a workspace
  window.location.hash = "#/";
  window.location.reload();
}

function Sidebar() {
  const { data } = useApi<any>("/api/info");
  const { data: bs } = useApi<any>("/api/benchmarks", 30000);
  const [ds, setDs] = useDataset();
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark">sx</div>
        <div>
          Systematic
          <small>Experiments</small>
        </div>
      </div>
      {(data?.workspaces?.length ?? 0) > 1 && (
        <div className="dataset-pick">
          <div className="nav-section" style={{ margin: "0 0 4px" }}>Workspace</div>
          <select value={data.workspace} onChange={(e) => switchWorkspace(e.target.value)} title={data.workspace}>
            {data.workspaces.map((w: string) => <option key={w} value={w}>{wsName(w)}</option>)}
          </select>
        </div>
      )}
      <div className="dataset-pick">
        <div className="nav-section" style={{ margin: "0 0 4px" }}>Dataset</div>
        <select value={ds} onChange={(e) => setDs(e.target.value)}>
          <option value="">All datasets</option>
          {(bs?.benchmarks ?? []).map((b: any) => <option key={b.id} value={b.id}>{b.id}</option>)}
        </select>
      </div>
      <nav className="nav">
        <NavLink to="/" end>
          <Icon d={I.home} />
          Overview
        </NavLink>
        <NavLink to="/runs">
          <Icon d={I.runs} />
          Runs
        </NavLink>
        <NavLink to="/sweeps">
          <Icon d={I.sweep} />
          Sweeps
        </NavLink>
        <NavLink to={ds ? `/benchmarks/${ds}` : "/benchmarks"} end={!ds}>
          <Icon d={I.bench} />
          {ds ? "Dataset & knowledge" : "Datasets"}
        </NavLink>
        <NavLink to="/devices">
          <Icon d={I.device} />
          Devices
        </NavLink>
        <NavLink to="/lineage">
          <Icon d={I.lineage} />
          Lineage
        </NavLink>
        <div className="nav-section">Workspace</div>
        <NavLink to="/settings">
          <Icon d={I.settings} />
          Settings
        </NavLink>
      </nav>
      <UpdateButton />
      <SyncButton />
      <div className="sidebar-foot">
        <div>{data?.project_name ?? "…"}</div>
        <div className="ws" title={data?.workspace}>
          {data?.host}
        </div>
      </div>
    </aside>
  );
}

export default function App() {
  return (
    <HashRouter>
      <div className={`app ${isTauri ? "tauri" : ""}`}>
        {isTauri && <div className="dragbar" data-tauri-drag-region />}
        <Sidebar />
        <main className="main">
          <Routes>
            <Route path="/" element={<Overview />} />
            <Route path="/runs" element={<Runs />} />
            <Route path="/runs/:id" element={<RunDetail />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/sweeps" element={<Sweeps />} />
            <Route path="/sweeps/:id" element={<SweepDetail />} />
            <Route path="/benchmarks" element={<Benchmarks />} />
            <Route path="/benchmarks/:id" element={<BenchmarkDetail />} />
            <Route path="/devices" element={<Devices />} />
            <Route path="/devices/compare" element={<DeviceCompare />} />
            <Route path="/devices/:id" element={<DeviceDetail />} />
            <Route path="/lineage" element={<Lineage />} />
            <Route path="/settings" element={<Settings />} />
          </Routes>
        </main>
      </div>
    </HashRouter>
  );
}
