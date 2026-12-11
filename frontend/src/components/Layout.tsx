import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { api } from "../api";
import { Role, useAuth } from "../auth";

const NAV: { to: string; label: string; roles?: Role[] }[] = [
  { to: "/dashboard", label: "Home" },
  { to: "/cases", label: "Cases", roles: ["patient", "clinician", "admin"] },
  { to: "/history", label: "History", roles: ["patient", "clinician", "admin"] },
  { to: "/notifications", label: "Notifications" },
  { to: "/models", label: "Models", roles: ["clinician", "researcher", "ml_engineer", "admin"] },
  { to: "/admin", label: "Administration", roles: ["admin"] },
  { to: "/profile", label: "Profile" },
];

export default function Layout() {
  const { user, logout } = useAuth();
  const [unread, setUnread] = useState(0);
  useEffect(() => {
    const load = () => api("/api/notifications/unread-count").then(d => setUnread(d.count)).catch(() => {});
    load(); const t = setInterval(load, 30000); return () => clearInterval(t);
  }, []);
  return (
    <div className="min-h-screen app-shell">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:p-2 focus:bg-white">Skip to content</a>
      <header className="topbar"><div className="topbar-inner">
        <NavLink to="/" className="brand"><span className="brand-mark">✳</span><span><b>DermAI</b><small>SKIN HEALTH PLATFORM</small></span></NavLink>
        <nav className="topnav" aria-label="Main">
          {NAV.filter(n => !n.roles || n.roles.includes(user!.role)).map(n => (
            <NavLink key={n.to} to={n.to} end={n.to === "/"} className={({ isActive }) => `topnav-link ${isActive ? "active" : ""}`}>
              {n.label}{n.to === "/notifications" && unread > 0 && <span className="ml-2 rounded-full bg-amber-tint text-amber text-xs px-1.5">{unread}</span>}
            </NavLink>))}
        </nav>
        <div className="topbar-user"><span className="avatar">{(user!.full_name || user!.email).slice(0,1).toUpperCase()}</span><span className="hidden sm:block max-w-[170px] truncate text-sm font-semibold">{user!.full_name || user!.email}</span><button className="btn btn-ghost btn-small" onClick={logout}>Sign out</button></div>
      </div></header>
      <main id="main" className="page-container"><Outlet />
        <footer className="mt-14 pt-5 border-t border-line text-xs text-mute">DermAI is a screening/research decision-support tool, not an autonomous diagnostic system. Use de-identified or public data only.</footer>
      </main>
    </div>
  );
}
