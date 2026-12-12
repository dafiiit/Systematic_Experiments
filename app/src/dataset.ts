import { useEffect, useState } from "react";

/** The dataset (benchmark) the app is scoped to; "" = all. Shared across pages, kept across restarts. */
const KEY = "sx.dataset";
const EVT = "sx-dataset";

export function getDataset(): string {
  return localStorage.getItem(KEY) ?? "";
}

export function setDataset(v: string) {
  if (v) localStorage.setItem(KEY, v);
  else localStorage.removeItem(KEY);
  window.dispatchEvent(new Event(EVT));
}

export function useDataset(): [string, (v: string) => void] {
  const [ds, setDs] = useState(getDataset());
  useEffect(() => {
    const f = () => setDs(getDataset());
    window.addEventListener(EVT, f);
    return () => window.removeEventListener(EVT, f);
  }, []);
  return [ds, setDataset];
}
