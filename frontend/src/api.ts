// Access token lives in memory; the refresh token in localStorage (trade-off: XSS exposure vs. staying signed in).
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";
let access: string | null = null;
const RK = "dermai_refresh";

export const setTokens = (a: string | null, r?: string | null) => {
  access = a;
  if (r === null) localStorage.removeItem(RK); else if (r) localStorage.setItem(RK, r);
};
export const hasRefresh = () => !!localStorage.getItem(RK);

export class ApiError extends Error {
  constructor(public status: number, message: string, public body?: any) { super(message); }
}

async function refresh(): Promise<boolean> {
  const r = localStorage.getItem(RK);
  if (!r) return false;
  const res = await fetch(`${BASE}/api/auth/refresh`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ refresh_token: r }) });
  if (!res.ok) { setTokens(null, null); return false; }
  const d = await res.json(); setTokens(d.access_token, d.refresh_token); return true;
}

export async function raw(path: string, init: RequestInit = {}, retry = true): Promise<Response> {
  const headers = new Headers(init.headers);
  if (access) headers.set("Authorization", `Bearer ${access}`);
  const res = await fetch(`${BASE}${path}`, { ...init, headers });
  if (res.status === 401 && retry && (await refresh())) return raw(path, init, false);
  return res;
}

export async function api<T = any>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, ...rest } = init;
  if (json !== undefined) { rest.method = rest.method ?? "POST"; rest.headers = { ...(rest.headers as any), "Content-Type": "application/json" }; rest.body = JSON.stringify(json); }
  const res = await raw(path, rest);
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const d = body?.detail;
    throw new ApiError(res.status, typeof d === "string" ? d : Array.isArray(d) ? d.map((x: any) => x.msg).join("; ") : `Request failed (${res.status})`, body);
  }
  return body as T;
}

export const form = (path: string, fd: FormData) => api(path, { method: "POST", body: fd });

export async function download(path: string, filename: string) {
  const res = await raw(path);
  if (!res.ok) throw new ApiError(res.status, "Download failed");
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a"); a.href = url; a.download = filename; a.click(); URL.revokeObjectURL(url);
}
