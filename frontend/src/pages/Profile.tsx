import { FormEvent, useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { ErrorNote, fmtDate, PageTitle, Section } from "../components/ui";

export default function Profile() {
  const { user, setUser } = useAuth(); const [name, setName] = useState(user!.full_name); const [email, setEmail] = useState(user!.notify_email);
  const [pw, setPw] = useState({ current: "", next: "" }); const [msg, setMsg] = useState<string | null>(null); const [err, setErr] = useState<string | null>(null); const [sessions, setSessions] = useState<any[]>([]);
  const load = useCallback(() => api("/api/auth/sessions").then(setSessions).catch(() => {}), []); useEffect(() => { load(); }, [load]);
  const save = async (e: FormEvent) => { e.preventDefault(); setErr(null); try { setUser(await api("/api/auth/me", { method: "PATCH", json: { full_name: name, notify_email: email } })); setMsg("Profile saved."); } catch (x: any) { setErr(x.message); } };
  const change = async (e: FormEvent) => { e.preventDefault(); setErr(null); try { await api("/api/auth/change-password", { json: { current_password: pw.current, new_password: pw.next } }); window.location.assign("/login"); } catch (x: any) { setErr(x.message); } };
  return (
    <>
      <PageTitle title="Profile & security" sub={`${user!.email} · ${user!.role.replace("_", " ")}`} />
      <ErrorNote error={err} />{msg && <p className="text-ok text-sm mb-3" role="status">{msg}</p>}
      <Section title="Profile"><form onSubmit={save} className="max-w-sm space-y-3">
        <div><label className="label" htmlFor="nm">Name</label><input id="nm" className="input" value={name} onChange={e => setName(e.target.value)} /></div>
        <label className="flex gap-2 text-sm"><input type="checkbox" checked={email} onChange={e => setEmail(e.target.checked)} />Also email me notifications (requires SMTP to be configured on the server)</label>
        <button className="btn btn-primary">Save profile</button></form></Section>
      <Section title="Change password"><form onSubmit={change} className="max-w-sm space-y-3">
        <div><label className="label" htmlFor="cp">Current password</label><input id="cp" type="password" autoComplete="current-password" className="input" required value={pw.current} onChange={e => setPw({ ...pw, current: e.target.value })} /></div>
        <div><label className="label" htmlFor="np">New password</label><input id="np" type="password" autoComplete="new-password" className="input" required value={pw.next} onChange={e => setPw({ ...pw, next: e.target.value })} /></div>
        <p className="text-xs text-mute">Changing your password signs you out on every device.</p><button className="btn btn-primary">Change password</button></form></Section>
      <Section title="Active sessions"><ul className="text-sm divide-y divide-line">{sessions.map(s => <li key={s.id} className="py-2 flex justify-between gap-4"><span>{fmtDate(s.created_at)} · {s.ip} <span className="text-mute break-all">{s.user_agent.slice(0, 70)}</span></span><button className="underline text-teal" onClick={() => api(`/api/auth/sessions/${s.id}`, { method: "DELETE" }).then(load)}>Revoke</button></li>)}</ul></Section>
    </>
  );
}
