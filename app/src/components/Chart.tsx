import * as echarts from "echarts";
import { useEffect, useRef, useState } from "react";

// Categorical palette (Vega/Tableau-10 order): distinguishable in light and dark.
export const PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#EECA3B", "#9D755D", "#FF9DA6", "#BAB0AC"];

export const STATUS_COLORS: Record<string, string> = {
  finished: "#2f9e5b",
  running: "#2f6fde",
  queued: "#9a9a92",
  failed: "#d64545",
  crashed: "#d64545",
  diverged: "#8a55c7",
  oom: "#e07b24",
  killed: "#c99a06",
  timeout: "#c99a06",
};

function cssVar(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function theme() {
  return {
    text: cssVar("--text"),
    text2: cssVar("--text-2"),
    text3: cssVar("--text-3"),
    border: cssVar("--border"),
    panel: cssVar("--panel"),
    accent: cssVar("--accent"),
    mono: cssVar("--mono"),
  };
}

function useDarkMode() {
  const [dark, setDark] = useState(() => window.matchMedia("(prefers-color-scheme: dark)").matches);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const f = () => setDark(mq.matches);
    mq.addEventListener("change", f);
    return () => mq.removeEventListener("change", f);
  }, []);
  return dark;
}

/** Shared axis/tooltip styling so every chart reads as one system. */
export function base(extra: echarts.EChartsOption = {}): echarts.EChartsOption {
  const t = theme();
  const axis = {
    axisLine: { lineStyle: { color: t.border } },
    axisTick: { show: false },
    axisLabel: { color: t.text3, fontSize: 11, hideOverlap: true },
    splitLine: { lineStyle: { color: t.border, type: "dashed" as const } },
    nameTextStyle: { color: t.text3, fontSize: 11 },
  };
  return {
    color: PALETTE,
    animation: false,
    textStyle: { fontFamily: "-apple-system, BlinkMacSystemFont, Inter, system-ui, sans-serif" },
    grid: { left: 8, right: 16, top: 14, bottom: 8, containLabel: true },
    tooltip: {
      trigger: "axis",
      backgroundColor: t.panel,
      borderColor: t.border,
      textStyle: { color: t.text, fontSize: 12 },
      confine: true,
    },
    xAxis: { ...axis, splitLine: { show: false } } as any,
    yAxis: { ...axis, scale: true } as any,
    ...extra,
  };
}

export function Chart({
  option,
  height = 220,
  onClick,
}: {
  option: echarts.EChartsOption;
  height?: number;
  onClick?: (p: any) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inst = useRef<echarts.ECharts | null>(null);
  const dark = useDarkMode();

  useEffect(() => {
    if (!ref.current) return;
    const c = echarts.init(ref.current, undefined, { renderer: "canvas" });
    inst.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      c.dispose();
      inst.current = null;
    };
  }, []);

  useEffect(() => {
    inst.current?.setOption(option, { notMerge: true });
  }, [option, dark]);

  useEffect(() => {
    const c = inst.current;
    if (!c || !onClick) return;
    c.on("click", onClick);
    return () => {
      c.off("click", onClick);
    };
  }, [onClick]);

  return <div ref={ref} style={{ width: "100%", height }} />;
}

/** TensorBoard-style debiased exponential moving average. */
export function smooth(points: [number, number][], weight: number): [number, number][] {
  if (!weight) return points;
  let last = 0;
  let n = 0;
  return points.map(([x, y]) => {
    last = last * weight + (1 - weight) * y;
    n++;
    return [x, last / (1 - Math.pow(weight, n))];
  });
}

export type Series = { name: string; points: [number, number][]; color?: string; width?: number; opacity?: number };

/** Line chart for metric curves: raw (faint) + smoothed (solid) when smoothing is on. */
export function lineOption(series: Series[], opts: { smoothing?: number; logY?: boolean; xName?: string; legend?: boolean } = {}): echarts.EChartsOption {
  const t = theme();
  const out: any[] = [];
  series.forEach((s, i) => {
    const color = s.color ?? PALETTE[i % PALETTE.length];
    if (opts.smoothing) {
      out.push({
        name: s.name + " (raw)", type: "line", data: s.points, showSymbol: false, silent: true,
        lineStyle: { width: 1, color, opacity: 0.22 }, itemStyle: { color }, tooltip: { show: false },
      });
    }
    out.push({
      name: s.name, type: "line", data: smooth(s.points, opts.smoothing ?? 0), showSymbol: s.points.length < 3,
      symbolSize: 5, lineStyle: { width: s.width ?? 1.8, color, opacity: s.opacity ?? 1 }, itemStyle: { color },
      emphasis: { focus: "series" },
    });
  });
  return base({
    xAxis: { ...(base().xAxis as any), type: "value", name: opts.xName, nameLocation: "end", min: "dataMin", max: "dataMax" },
    yAxis: { ...(base().yAxis as any), type: opts.logY ? "log" : "value" },
    tooltip: {
      ...(base().tooltip as any),
      valueFormatter: (v: any) => (typeof v === "number" ? Number(v.toPrecision(5)).toString() : v),
    },
    legend: opts.legend ? { show: true, top: 0, textStyle: { color: t.text2, fontSize: 11 }, type: "scroll" } : undefined,
    grid: { left: 8, right: 16, top: opts.legend ? 28 : 12, bottom: 4, containLabel: true },
    series: out,
  });
}
