import { useCallback, useEffect, useRef, useState } from "react";

/** True when running inside the Tauri desktop app. */
export const isTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

type Envelope = { status: number; data: any };

/**
 * One function, two transports:
 *  - desktop app: Tauri command `sx_request` → Python sidecar over stdio (no port)
 *  - web app: HTTP to `sx ui` / `sx serve`
 */
export async function request<T = any>(method: string, path: string, body?: unknown): Promise<T> {
  if (isTauri) {
    const { invoke } = await import("@tauri-apps/api/core");
    const r = await invoke<Envelope>("sx_request", { method, path, body: body ?? null });
    if (r.status >= 400) throw new Error(r.data?.error ?? `error ${r.status}`);
    return r.data as T;
  }
  const res = await fetch(path, {
    method,
    headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({ error: res.statusText }));
  if (!res.ok) throw new Error(data?.error ?? `error ${res.status}`);
  return data as T;
}

export const get = <T = any>(path: string) => request<T>("GET", path);
export const post = <T = any>(path: string, body?: unknown) => request<T>("POST", path, body ?? {});
export const put = <T = any>(path: string, body?: unknown) => request<T>("PUT", path, body ?? {});

/** Fetch `path`; re-fetch every `poll` ms while `poll` is truthy (live runs). */
export function useApi<T = any>(path: string | null, poll?: number | false) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const pathRef = useRef(path);
  pathRef.current = path;

  const load = useCallback(
    async (quiet = false) => {
      if (!path) return;
      if (!quiet) setLoading(true);
      try {
        const d = await get<T>(path);
        if (pathRef.current === path) {
          setData(d);
          setError(null);
        }
      } catch (e: any) {
        if (pathRef.current === path) setError(String(e?.message ?? e));
      } finally {
        if (!quiet) setLoading(false);
      }
    },
    [path],
  );

  useEffect(() => {
    setData(null);
    load();
  }, [load]);

  useEffect(() => {
    if (!poll || !path) return;
    const t = setInterval(() => load(true), poll);
    return () => clearInterval(t);
  }, [poll, path, load]);

  return { data, error, loading, reload: () => load(true) };
}
