import { useEffect, useRef, useState } from "react";
import { useApi } from "../api";
import { fmtNum } from "../fmt";
import { Loading, RunLink, Seg, Stat } from "./ui";

type Order = "worst" | "median" | "best" | "random" | "regressed" | "improved";

const C_TRUE = "#3fb950";
const C_PRED = "#f85149";
const C_VS = "#58a6ff";

// segmentation classes: distinct colours (void = 255 is left transparent)
const SEG_COLORS = ["#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
  "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000", "#aaffc3", "#808000", "#ffd8b1", "#000075", "#808080", "#ff7f0e", "#17becf", "#b0c4de"];
const segColor = (c: number) => SEG_COLORS[c % SEG_COLORS.length];
const hexRgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const SEG_RGB = SEG_COLORS.map(hexRgb);
export type SegLayer = "pred" | "true" | "errors" | "vs" | "none";

function decodeMask(m: any): Uint8Array | null {
  if (!m?.mask) return null;
  const raw = atob(m.mask);
  const out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
  return out;
}

/** Colour a label mask (or the error map) over the image pixels in place. */
function overlaySeg(img: ImageData, it: any, layer: SegLayer, alpha: number) {
  if (layer === "none") return;
  const P = decodeMask(it.preds), T = decodeMask(it.targets), V = decodeMask(it.vs_preds);
  const n = img.width * img.height;
  for (let p = 0; p < n; p++) {
    let rgb: number[] | null = null;
    if (layer === "errors") {
      if (!P || !T || T[p] === 255) continue;
      rgb = P[p] === T[p] ? [63, 185, 80] : [248, 81, 73];
    } else {
      const m = layer === "pred" ? P : layer === "true" ? T : V;
      if (!m || m[p] === 255) continue;
      rgb = SEG_RGB[m[p] % SEG_RGB.length];
    }
    const a = layer === "errors" && P && T && P[p] === T[p] ? alpha * 0.35 : alpha;
    for (let c = 0; c < 3; c++) img.data[4 * p + c] = Math.round(img.data[4 * p + c] * (1 - a) + rgb[c] * a);
  }
}

/** One sample: the input image with true (green) and predicted (red) keypoints; blue = the comparison run.
 *  Segmentation: the chosen mask (prediction, truth, errors or the comparison run) coloured over the image. */
function SampleImage({ it, scale, showVs, layer = "pred", alpha = 0.55 }: { it: any; scale: number; showVs: boolean; layer?: SegLayer; alpha?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !it.pixels) return;
    const [h, w, ch] = it.shape;
    const raw = atob(it.pixels);
    const img = new ImageData(w, h);
    for (let p = 0; p < w * h; p++) {
      for (let c = 0; c < 3; c++) img.data[4 * p + c] = raw.charCodeAt(ch ? p * ch + (ch >= 3 ? c : 0) : p);
      img.data[4 * p + 3] = 255;
    }
    if (it.preds?.mask || it.targets?.mask) overlaySeg(img, it, layer, alpha);
    const tmp = document.createElement("canvas");
    tmp.width = w;
    tmp.height = h;
    tmp.getContext("2d")!.putImageData(img, 0, 0);
    cv.width = w * scale;
    cv.height = h * scale;
    const g = cv.getContext("2d")!;
    g.imageSmoothingEnabled = false;
    g.drawImage(tmp, 0, 0, w * scale, h * scale);
    const pts = (a?: any[]) => (Array.isArray(a) && Array.isArray(a[0]) ? a : []);
    const T = pts(it.targets), P = pts(it.preds), V = showVs ? pts(it.vs_preds) : [];
    const r = Math.max(2, scale * 0.9);
    g.lineWidth = Math.max(1, scale / 3);
    P.forEach((p, k) => {
      const t = T[k];
      if (t && t[0] != null && p[0] != null) {
        g.strokeStyle = "rgba(248,81,73,0.7)";
        g.beginPath();
        g.moveTo(t[0] * scale, t[1] * scale);
        g.lineTo(p[0] * scale, p[1] * scale);
        g.stroke();
      }
    });
    const dot = (p: any, color: string, cross: boolean) => {
      if (!p || p[0] == null) return;
      const x = p[0] * scale, y = p[1] * scale;
      g.strokeStyle = color;
      g.fillStyle = color;
      g.beginPath();
      if (cross) {
        g.moveTo(x - r, y - r); g.lineTo(x + r, y + r); g.moveTo(x + r, y - r); g.lineTo(x - r, y + r);
        g.stroke();
      } else {
        g.arc(x, y, r * 0.8, 0, 2 * Math.PI);
        g.fill();
      }
    };
    V.forEach((p) => dot(p, C_VS, true));
    T.forEach((p) => dot(p, C_TRUE, false));
    P.forEach((p) => dot(p, C_PRED, true));
  }, [it, scale, showVs, layer, alpha]);
  if (!it.pixels) return <div className="muted small">no input stored</div>;
  return <canvas ref={ref} style={{ display: "block", borderRadius: 4, imageRendering: "pixelated" }} />;
}

function Histogram({ hist, marks }: { hist: any; marks: number[] }) {
  const W = 360, H = 70;
  const max = Math.max(...hist.counts, 1);
  const n = hist.counts.length;
  const e = hist.edges as number[];
  const pos = (v: number) => {
    const f = hist.log ? (Math.log(v) - Math.log(e[0])) / (Math.log(e[n]) - Math.log(e[0])) : (v - e[0]) / (e[n] - e[0]);
    return Math.min(W, Math.max(0, f * W));
  };
  return (
    <svg width={W} height={H + 14} style={{ display: "block" }}>
      {hist.counts.map((c: number, i: number) => (
        <rect key={i} x={(i * W) / n + 0.5} width={W / n - 1} y={H - (H * c) / max} height={(H * c) / max} fill="var(--accent, #4C78A8)" opacity={0.75}>
          <title>{`${fmtNum(e[i], 3)} – ${fmtNum(e[i + 1], 3)}: ${c} samples`}</title>
        </rect>
      ))}
      {marks.map((v, i) => <line key={i} x1={pos(v)} x2={pos(v)} y1={0} y2={H} stroke={C_PRED} strokeWidth={1.5} />)}
      <text x={0} y={H + 12} fontSize={10} fill="currentColor" opacity={0.6}>{fmtNum(e[0], 2)}</text>
      <text x={W} y={H + 12} fontSize={10} fill="currentColor" opacity={0.6} textAnchor="end">{fmtNum(e[n], 2)}{hist.log ? " (log)" : ""}</text>
    </svg>
  );
}

/** Per-sample results of a run: where the model is worst, compared with another run if wanted. */
export default function Samples({ runId }: { runId: string }) {
  const [split, setSplit] = useState("val");
  const [order, setOrder] = useState<Order>("worst");
  const [n, setN] = useState(24);
  const [vsInput, setVsInput] = useState("");
  const [vs, setVs] = useState("");
  const [open, setOpen] = useState<any>(null);
  const [scaleSet, setScale] = useState<number | null>(null);
  const [layer, setLayer] = useState<SegLayer>("pred");
  const [alpha, setAlpha] = useState(0.55);
  const q = `split=${split}&order=${order}&n=${n}${vs ? `&vs=${encodeURIComponent(vs)}` : ""}`;
  const { data } = useApi<any>(`/api/runs/${runId}/samples?${q}`);
  if (!data) return <Loading />;
  if (!data.n && !data.stats) return <div className="muted">This run recorded no per-sample results. Call <span className="mono">sx.log_samples(loss, inputs=..., preds=..., targets=...)</span> after evaluating.</div>;
  const s = data.stats, meta = data.meta, names: string[] | null = meta.names;
  const scale = scaleSet ?? ((data.items[0]?.shape?.[0] ?? 0) >= 128 ? 1 : 2); // large images (segmentation) start at 1×
  const kname = (k: number) => names?.[k] ?? `#${k}`;
  const orders: { id: Order; label: string }[] = [
    { id: "worst", label: "Worst" }, { id: "median", label: "Typical" }, { id: "best", label: "Best" }, { id: "random", label: "Random" },
    ...(data.vs ? [{ id: "regressed" as Order, label: "Worse than vs" }, { id: "improved" as Order, label: "Better than vs" }] : []),
  ];
  return (
    <div>
      <div className="panel" style={{ marginBottom: 14 }}>
        <div className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "center" }}>
          <h3 style={{ margin: 0 }}>Samples</h3>
          {data.splits.length > 1 && (
            <select value={split} onChange={(e) => setSplit(e.target.value)}>{data.splits.map((x: string) => <option key={x}>{x}</option>)}</select>
          )}
          <span className="muted small">{meta.kind} · {meta.loss_name} per sample · split {data.split}</span>
        </div>
        <div className="row" style={{ gap: 24, marginTop: 10, flexWrap: "wrap", alignItems: "flex-start" }}>
          <div className="row" style={{ gap: 18, flexWrap: "wrap" }}>
            <Stat label="Samples" value={s.n} />
            <Stat label="Mean" value={fmtNum(s.mean, 3)} />
            <Stat label="Median" value={fmtNum(s.median, 3)} info="median" />
            <Stat label="90th pct" value={fmtNum(s.p90, 3)} info="p90" />
            <Stat label="Worst" value={fmtNum(s.max, 3)} />
            <Stat label="Worst 10 % carry" value={`${Math.round(100 * s.top10_share)} %`} hint="share of the total loss" info="top10_share" />
          </div>
          <div>
            <Histogram hist={data.hist} marks={data.items.slice(0, 1).map((it: any) => it.loss).filter((v: any) => v != null)} />
            <div className="muted small">Loss distribution; red line: first sample shown.</div>
          </div>
          {data.kp_mean && (
            <div style={{ minWidth: 220 }}>
              <div className="muted small" style={{ marginBottom: 4 }}>Mean error per keypoint (px)</div>
              {(() => {
                const mx = Math.max(...data.kp_mean.filter((v: any) => v != null), 1e-9);
                return data.kp_mean.map((v: number | null, k: number) => (
                  <div key={k} className="row small" style={{ gap: 6, alignItems: "center" }}>
                    <span style={{ width: 150, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} className="mono">{kname(k)}</span>
                    <div style={{ width: 80 * ((v ?? 0) / mx), height: 7, background: C_PRED, opacity: 0.7, borderRadius: 2 }} />
                    <span className="mono muted">{v == null ? "–" : v.toFixed(2)}</span>
                  </div>
                ));
              })()}
            </div>
          )}
          {data.class_err && (
            <div style={{ minWidth: 240 }}>
              <div className="muted small" style={{ marginBottom: 4 }}>Pixels of each class predicted wrong (whole split)</div>
              {data.class_err.map((v: number | null, k: number) => v == null ? null : (
                <div key={k} className="row small" style={{ gap: 6, alignItems: "center" }}>
                  <i style={{ width: 9, height: 9, borderRadius: 2, background: segColor(k), display: "inline-block" }} />
                  <span style={{ width: 90, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} className="mono">{kname(k)}</span>
                  <div style={{ width: 90 * v, height: 7, background: C_PRED, opacity: 0.7, borderRadius: 2 }} />
                  <span className="mono muted">{(100 * v).toFixed(0)} %</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "center", marginBottom: 10 }}>
        <Seg options={orders} value={order} onChange={(o) => { setOrder(o); setN(24); }} />
        <form className="row" style={{ gap: 6 }} onSubmit={(e) => { e.preventDefault(); setVs(vsInput.trim()); if (!vsInput.trim() && (order === "regressed" || order === "improved")) setOrder("worst"); }}>
          <input placeholder="compare with run…" value={vsInput} onChange={(e) => setVsInput(e.target.value)} style={{ width: 150 }} />
          <button type="submit">{vsInput.trim() ? "Compare" : "Clear"}</button>
        </form>
        {data.vs && <span className="small">vs <RunLink id={data.vs} /> <span style={{ color: C_VS }}>✕ its predictions</span></span>}
        {vs && !data.vs && <span className="error small">{vs}: no per-sample results on the same samples</span>}
        <Seg options={[{ id: "1", label: "1×" }, { id: "2", label: "2×" }, { id: "3", label: "3×" }]} value={String(scale) as any} onChange={(v) => setScale(Number(v))} />
        {meta.kind === "segmentation" && (
          <>
            <Seg options={[{ id: "pred", label: "Prediction" }, { id: "true", label: "Truth" }, { id: "errors", label: "Errors" },
              ...(data.vs ? [{ id: "vs" as SegLayer, label: "vs run" }] : []), { id: "none", label: "Image" }]} value={layer} onChange={setLayer} />
            <label className="row small muted" style={{ gap: 4 }}>opacity
              <input type="range" min={0.1} max={1} step={0.05} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} style={{ width: 70 }} />
            </label>
            {layer === "errors" && <span className="small"><span style={{ color: C_TRUE }}>■ right</span> <span style={{ color: C_PRED }}>■ wrong</span></span>}
          </>
        )}
        {meta.kind === "keypoints" && (
          <span className="small"><span style={{ color: C_TRUE }}>● true</span> <span style={{ color: C_PRED }}>✕ predicted</span></span>
        )}
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 10 }}>
        {data.items.map((it: any) => {
          const worstK = it.kp_err ? it.kp_err.reduce((b: number, v: number | null, k: number) => (v != null && (it.kp_err[b] == null || v > it.kp_err[b]) ? k : b), 0) : null;
          return (
            <div key={it.i} className="panel" style={{ padding: 6, cursor: "pointer", width: "min-content" }} onClick={() => setOpen(it)}>
              <SampleImage it={it} scale={scale} showVs={!!data.vs} layer={layer} alpha={alpha} />
              <div className="small mono" style={{ marginTop: 4 }}>{fmtNum(it.loss, 3)}{it.acc != null && <span className="muted"> · acc {(100 * it.acc).toFixed(1)} %</span>}{it.vs_loss != null && <span className="muted"> vs {fmtNum(it.vs_loss, 3)}</span>}</div>
              <div className="small muted" style={{ whiteSpace: "nowrap" }}>#{it.id ?? it.i} · rank {it.rank}{worstK != null && it.kp_err[worstK] != null ? ` · ${kname(worstK)} ${it.kp_err[worstK].toFixed(1)}px` : ""}</div>
            </div>
          );
        })}
      </div>
      {data.items.length >= n && n < s.n && <button style={{ marginTop: 10 }} onClick={() => setN(n + 24)}>Show more</button>}

      {open && (
        <div onClick={() => setOpen(null)} style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.55)", zIndex: 50, display: "flex", alignItems: "center", justifyContent: "center" }}>
          <div className="panel" onClick={(e) => e.stopPropagation()} style={{ display: "flex", gap: 18, maxWidth: "90vw", maxHeight: "90vh", overflow: "auto" }}>
            {meta.kind === "segmentation" ? (
              <div className="row" style={{ gap: 8, alignItems: "flex-start" }}>
                {(["none", "true", "pred", "errors"] as SegLayer[]).map((l) => (
                  <div key={l}>
                    <div className="muted small">{{ none: "image", true: "truth", pred: "prediction", errors: "errors" }[l as string]}</div>
                    <SampleImage it={open} scale={Math.max(1, Math.floor(260 / (open.shape?.[1] ?? 64)))} showVs={false} layer={l} alpha={l === "none" ? 0 : 0.7} />
                  </div>
                ))}
              </div>
            ) : (
              <SampleImage it={open} scale={5} showVs={!!data.vs} />
            )}
            <div>
              <h3 style={{ marginTop: 0 }}>Sample #{open.id ?? open.i}</h3>
              <div className="small">{meta.loss_name} <span className="mono">{fmtNum(open.loss, 4)}</span> · rank {open.rank} of {s.n}
                {open.vs_loss != null && <> · vs run <span className="mono">{fmtNum(open.vs_loss, 4)}</span></>}</div>
              {open.kp_err && (
                <table className="small" style={{ marginTop: 10 }}>
                  <thead><tr><th style={{ textAlign: "left" }}>Keypoint</th><th>Error (px)</th><th>True</th><th>Predicted</th></tr></thead>
                  <tbody>
                    {open.kp_err.map((v: number | null, k: number) => (
                      <tr key={k}>
                        <td className="mono">{kname(k)}</td>
                        <td className="mono" style={{ textAlign: "right", color: v != null && v > 2 * (data.kp_mean?.[k] ?? Infinity) ? C_PRED : undefined }}>{v == null ? "unlabelled" : v.toFixed(2)}</td>
                        <td className="mono muted">{open.targets?.[k]?.map((c: any) => (c == null ? "–" : c.toFixed(1))).join(", ")}</td>
                        <td className="mono muted">{open.preds?.[k]?.map((c: any) => (c == null ? "–" : c.toFixed(1))).join(", ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
              {meta.kind === "segmentation" && open.acc != null && <div className="small">pixel accuracy <span className="mono">{(100 * open.acc).toFixed(1)} %</span></div>}
              {meta.kind === "segmentation" && (
                <div className="small" style={{ marginTop: 8, display: "grid", gridTemplateColumns: "repeat(2, auto)", gap: "2px 12px" }}>
                  {(names ?? []).map((nm, k) => <span key={k}><i style={{ display: "inline-block", width: 9, height: 9, background: segColor(k), marginRight: 4, borderRadius: 2 }} />{nm}</span>)}
                </div>
              )}
              {!open.kp_err && open.preds != null && meta.kind !== "segmentation" && <pre className="small">{JSON.stringify({ target: open.targets, pred: open.preds }, null, 1)}</pre>}
              <button style={{ marginTop: 12 }} onClick={() => setOpen(null)}>Close</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
