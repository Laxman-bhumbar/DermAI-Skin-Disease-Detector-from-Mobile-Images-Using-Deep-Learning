import { createContext, ReactNode, useContext, useEffect, useState } from "react";
import { api, hasRefresh, setTokens } from "./api";

export type Role = "patient" | "clinician" | "researcher" | "ml_engineer" | "admin";
export interface User { id: string; email: string; full_name: string; role: Role; requested_role?: string | null; notify_email: boolean }
interface Ctx { user: User | null; loading: boolean; login(email: string, password: string): Promise<void>; register(email: string, password: string, name: string, requestedRole?: string): Promise<void>; logout(): Promise<void>; setUser(u: User): void }
const C = createContext<Ctx>(null as any);
export const useAuth = () => useContext(C);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    (async () => {
      try {
        if (hasRefresh()) {
          const r = localStorage.getItem("dermai_refresh");
          const d = await fetch("/api/auth/refresh", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ refresh_token: r }) });
          if (d.ok) { const t = await d.json(); setTokens(t.access_token, t.refresh_token); setUser(t.user); } else setTokens(null, null);
        }
      } finally { setLoading(false); }
    })();
  }, []);
  const done = (t: any) => { setTokens(t.access_token, t.refresh_token); setUser(t.user); };
  return (
    <C.Provider value={{ user, loading, setUser,
      login: async (email, password) => done(await api("/api/auth/login", { json: { email, password } })),
      register: async (email, password, full_name, requested_role = "patient") => done(await api("/api/auth/register", { json: { email, password, full_name, requested_role } })),
      logout: async () => { try { await api("/api/auth/logout", { json: { refresh_token: localStorage.getItem("dermai_refresh") } }); } catch {} setTokens(null, null); setUser(null); } }}>
      {children}
    </C.Provider>
  );
}
