import { FormEvent, useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { Badge, ErrorNote, fmtDate, PageTitle, Section } from "../components/ui";

const ROLES = ["patient", "clinician", "researcher", "ml_engineer", "admin"];

export default function Admin() {
  const [users, setUsers] = useState<any[]>([]); const [audit, setAudit] = useState<any[]>([]); const [health, setHealth] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null); const [af, setAf] = useState("");
  const [nu, setNu] = useState({ email: "", password: "", full_name: "", role: "clinician" });
  const load = useCallback(async () => { try { setUsers(await api("/api/admin/users")); setAudit(await api(`/api/admin/audit?action=${af}`)); setHealth(await api("/api/admin/platform-health")); } catch (e: any) { setErr(e.message); } }, [af]);
  useEffect(() => { load(); }, [load]);
  const patch = async (id: string, body: any) => { setErr(null); try { await api(`/api/admin/users/${id}`, { method: "PATCH", json: body }); load(); } catch (e: any) { setErr(e.message); } };
  const create = async (e: FormEvent) => { e.preventDefault(); setErr(null); try { await api("/api/admin/users", { json: nu }); setNu({ ...nu, email: "", password: "", full_name: "" }); load(); } catch (x: any) { setErr(x.message); } };
  return (
    <>
      <PageTitle title="Administration" />
      <ErrorNote error={err} />
      {health && <Section title="Platform health"><div className="flex flex-wrap gap-6 text-sm"><span>Status <Badge kind={health.status === "ok" ? "good" : "poor"}>{health.status}</Badge></span>
        {Object.entries<string>(health.checks).map(([k, v]) => <span key={k}>{k} <Badge kind={v === "ok" ? "pass" : "fail"}>{v}</Badge></span>)}
        <span>PyTorch <Badge kind={health.pytorch_available ? "pass" : "warn"}>{health.pytorch_available ? "available" : "missing"}</Badge></span><span>Active model <b>{health.active_model ?? "none"}</b></span><span>Uptime {Math.round(health.uptime_seconds / 60)} min</span><span>Storage {health.storage_backend}</span></div>
        <p className="text-xs text-mute mt-2">Request, latency and inference metrics are exposed to Prometheus at /metrics (Grafana in docker-compose).</p></Section>}
      <Section title="Users">
        <form onSubmit={create} className="flex flex-wrap gap-2 items-end mb-4">
          <div><label className="label" htmlFor="ne">Email</label><input id="ne" className="input" type="email" required value={nu.email} onChange={e => setNu({ ...nu, email: e.target.value })} /></div>
          <div><label className="label" htmlFor="nn">Name</label><input id="nn" className="input" value={nu.full_name} onChange={e => setNu({ ...nu, full_name: e.target.value })} /></div>
          <div><label className="label" htmlFor="np">Temporary password</label><input id="np" className="input" type="password" required value={nu.password} onChange={e => setNu({ ...nu, password: e.target.value })} /></div>
          <div><label className="label" htmlFor="nr">Role</label><select id="nr" className="input" value={nu.role} onChange={e => setNu({ ...nu, role: e.target.value })}>{ROLES.map(r => <option key={r}>{r}</option>)}</select></div>
          <button className="btn btn-primary">Create user</button></form>
        <div className="overflow-x-auto"><table className="table"><thead><tr><th>Email</th><th>Name</th><th>Requested role</th><th>Assigned role</th><th>Active</th><th>Last login</th></tr></thead><tbody>
          {users.map(u => <tr key={u.id}><td>{u.email}</td><td>{u.full_name}</td><td><Badge kind={u.requested_role ? "medium" : "pending"}>{u.requested_role ?? "—"}</Badge></td><td><select aria-label={`Role for ${u.email}`} className="input w-auto py-1" value={u.role} onChange={e => patch(u.id, { role: e.target.value })}>{ROLES.map(r => <option key={r}>{r}</option>)}</select></td>
            <td><input type="checkbox" aria-label={`Active: ${u.email}`} checked={u.is_active} onChange={e => patch(u.id, { is_active: e.target.checked })} /></td><td>{fmtDate(u.last_login)}</td></tr>)}</tbody></table></div></Section>
      <Section title="Audit log" aside={<input aria-label="Filter by action prefix" className="input w-48" placeholder="action prefix, e.g. auth" value={af} onChange={e => setAf(e.target.value)} />}>
        <div className="overflow-x-auto"><table className="table"><thead><tr><th>Time</th><th>Action</th><th>User</th><th>Resource</th><th>IP</th></tr></thead><tbody>
          {audit.map(a => <tr key={a.id}><td className="whitespace-nowrap">{fmtDate(a.at)}</td><td>{a.action}</td><td className="font-mono text-xs">{a.user_id?.slice(0, 8)}</td><td className="font-mono text-xs break-all">{a.resource}</td><td>{a.ip}</td></tr>)}</tbody></table></div></Section>
    </>
  );
}
