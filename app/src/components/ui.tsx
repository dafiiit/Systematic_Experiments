import { marked } from "marked";
import { ReactNode, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { explain } from "../glossary";

export function Status({ s }: { s?: string | null }) {
  const st = s ?? "unknown";
  return (
    <span className={`badge s-${st}`}>
      <span className="dot" />
      {st}
    </span>
  );
}

export function Level({ l, title }: { l?: string | null; title?: string }) {
  if (!l) return <span className="muted">–</span>;
  return (
    <span className={`lvl lvl-${l}`} title={title ?? LEVEL_TEXT[l]}>
      {l}
    </span>
  );
}

export const LEVEL_TEXT: Record<string, string> = {
  L0: "L0 recorded: all inputs are captured",
  L1: "L1 re-runnable: the experiment has been executed more than once",
  L2: "L2 statistically reproducible: enough seeds, and a second platform agrees within the benchmark's tolerance",
};

export function Loading() {
  return <div className="loading">Loading…</div>;
}

export function ErrorBox({ error }: { error: string | null }) {
  if (!error) return null;
  return <div className="error">{error}</div>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>;
}

export function RunLink({ id, name }: { id: string; name?: string | null }) {
  return (
    <Link to={`/runs/${id}`} className="mono nowrap" onClick={(e) => e.stopPropagation()}>
      {name ? (
        <>
          {name} <span className="muted">{id.replace("run-", "#")}</span>
        </>
      ) : (
        id
      )}
    </Link>
  );
}

export function Markdown({ text }: { text: string }) {
  const html = useMemo(() => marked.parse(text || "", { async: false }) as string, [text]);
  return <div className="md" dangerouslySetInnerHTML={{ __html: html }} />;
}

export function Tabs<T extends string>({
  tabs,
  value,
  onChange,
}: {
  tabs: { id: T; label: string; count?: number | null; hidden?: boolean }[];
  value: T;
  onChange: (t: T) => void;
}) {
  return (
    <div className="tabs">
      {tabs
        .filter((t) => !t.hidden)
        .map((t) => (
          <button key={t.id} className={value === t.id ? "active" : ""} onClick={() => onChange(t.id)}>
            {t.label}
            {t.count != null && <span className="count">{t.count}</span>}
          </button>
        ))}
    </div>
  );
}

export function Seg<T extends string>({ options, value, onChange }: { options: { id: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div className="seg">
      {options.map((o) => (
        <button key={o.id} className={o.id === value ? "active" : ""} onClick={() => onChange(o.id)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export type Col<R> = {
  key: string;
  label: ReactNode;
  render: (r: R) => ReactNode;
  sort?: (r: R) => any;
  num?: boolean;
  className?: string;
};

/** Sortable table; clicking a header toggles asc/desc. */
export function DataTable<R>({
  rows,
  cols,
  onRowClick,
  rowKey,
  initialSort,
  selected,
  empty,
  maxHeight,
}: {
  rows: R[];
  cols: Col<R>[];
  onRowClick?: (r: R) => void;
  rowKey: (r: R) => string;
  initialSort?: { key: string; dir: 1 | -1 };
  selected?: Set<string>;
  empty?: ReactNode;
  maxHeight?: number;
}) {
  const [sort, setSort] = useState(initialSort ?? null);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    const c = cols.find((c) => c.key === sort.key);
    if (!c?.sort) return rows;
    return [...rows].sort((a, b) => {
      const va = c.sort!(a);
      const vb = c.sort!(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      return (va < vb ? -1 : va > vb ? 1 : 0) * sort.dir;
    });
  }, [rows, cols, sort]);
  if (!rows.length) return <>{empty ?? <Empty>Nothing here yet.</Empty>}</>;
  return (
    <div className="table-wrap" style={maxHeight ? { maxHeight, overflowY: "auto" } : undefined}>
      <table>
        <thead>
          <tr>
            {cols.map((c) => (
              <th
                key={c.key}
                className={`${c.sort ? "sortable" : ""} ${c.num ? "num" : ""}`}
                onClick={() => c.sort && setSort((s) => ({ key: c.key, dir: s?.key === c.key ? ((-s.dir) as 1 | -1) : -1 }))}
              >
                {c.label}
                {sort?.key === c.key ? (sort.dir === 1 ? " ↑" : " ↓") : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r) => {
            const k = rowKey(r);
            return (
              <tr key={k} className={`${onRowClick ? "click" : ""} ${selected?.has(k) ? "selected" : ""}`} onClick={() => onRowClick?.(r)}>
                {cols.map((c) => (
                  <td key={c.key} className={`${c.num ? "num" : ""} ${c.className ?? ""}`}>
                    {c.render(r)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function Stat({ label, value, hint, info }: { label: string; value: ReactNode; hint?: ReactNode; info?: string }) {
  return (
    <div className="panel stat">
      <div className="label">{label}{info && <Info k={info} />}</div>
      <div className="value">{value}</div>
      {hint && <div className="hint">{hint}</div>}
    </div>
  );
}

/** A small ⓘ button next to a metric or term; click for a plain-language explanation. */
export function Info({ k, entry }: { k?: string; entry?: { title: string; text: string; read?: string } | null }) {
  const [open, setOpen] = useState(false);
  const e = entry ?? (k ? explain(k) : null);
  if (!e) return null;
  return (
    <span className="info-wrap" onClick={(ev) => ev.stopPropagation()}>
      <button type="button" className="info-btn" aria-label={`What is ${e.title}?`} onClick={() => setOpen((o) => !o)}>i</button>
      {open && (
        <span className="info-pop" role="dialog">
          <strong>{e.title}</strong>
          <span>{e.text}</span>
          {e.read && <span className="info-read"><em>How to read it:</em> {e.read}</span>}
          <button type="button" className="link small" onClick={() => setOpen(false)}>close</button>
        </span>
      )}
    </span>
  );
}
