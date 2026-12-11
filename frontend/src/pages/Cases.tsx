import { FormEvent, useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import { Badge, Empty, ErrorNote, fmtDate, PageTitle, pct, Section } from "../components/ui";

export function Cases() {
  const { user } = useAuth(); const nav = useNavigate();
  const [rows, setRows] = useState<any[]>([]); const [q, setQ] = useState(""); const [status, setStatus] = useState(""); const [review, setReview] = useState(false);
  const [open, setOpen] = useState(false); const [err, setErr] = useState<string | null>(null);
  const [f, setF] = useState({ patient_ref: "", age: "", gender: "", medical_history: "", allergies: "" });
  const load = useCallback(() => api(`/api/cases?q=${encodeURIComponent(q)}&status=${status}&needs_review=${review}`).then(setRows).catch(e => setErr(e.message)), [q, status, review]);
  useEffect(() => { load(); }, [load]);
  const create = async (e: FormEvent) => {
    e.preventDefault(); setErr(null);
    try { const c = await api("/api/cases", { json: { ...f, age: f.age ? Number(f.age) : null } }); nav(`/cases/${c.id}`); } catch (x: any) { setErr(x.message); }
  };
  return (
    <>
      <PageTitle title="Cases" sub="Each case groups the images and analyses for one skin concern." actions={<button className="btn btn-primary" onClick={() => setOpen(!open)}>{open ? "Cancel" : "New case"}</button>} />
      {open && (
        <form onSubmit={create} className="border border-line bg-white rounded-md p-5 mb-8 grid md:grid-cols-2 gap-4">
          <p className="md:col-span-2 text-sm bg-amber-tint text-amber rounded px-3 py-2">Do not enter real names or identifiers. Use a pseudonymous reference such as “demo-017”.</p>
          <div><label className="label" htmlFor="pr">Pseudonymous reference</label><input id="pr" className="input" value={f.patient_ref} onChange={e => setF({ ...f, patient_ref: e.target.value })} /></div>
          <div className="grid grid-cols-2 gap-4"><div><label className="label" htmlFor="age">Age</label><input id="age" type="number" min={0} max={120} className="input" value={f.age} onChange={e => setF({ ...f, age: e.target.value })} /></div>
            <div><label className="label" htmlFor="g">Gender</label><input id="g" className="input" value={f.gender} onChange={e => setF({ ...f, gender: e.target.value })} /></div></div>
          <div><label className="label" htmlFor="mh">Relevant medical history</label><textarea id="mh" className="input" rows={3} value={f.medical_history} onChange={e => setF({ ...f, medical_history: e.target.value })} /></div>
          <div><label className="label" htmlFor="al">Known allergies</label><textarea id="al" className="input" rows={3} value={f.allergies} onChange={e => setF({ ...f, allergies: e.target.value })} /></div>
          <div className="md:col-span-2"><ErrorNote error={err} /><button className="btn btn-primary">Create case</button></div>
        </form>)}
      <div className="flex flex-wrap gap-3 mb-4">
        <input aria-label="Search cases" className="input max-w-xs" placeholder="Search case ID or reference" value={q} onChange={e => setQ(e.target.value)} />
        <select aria-label="Status" className="input max-w-[11rem]" value={status} onChange={e => setStatus(e.target.value)}><option value="">All statuses</option><option value="open">Open</option><option value="under_review">Under review</option><option value="closed">Closed</option></select>
        {user!.role !== "patient" && <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={review} onChange={e => setReview(e.target.checked)} />Needs review</label>}
      </div>
      <ErrorNote error={open ? null : err} />
      {rows.length === 0 ? <Empty>No cases yet. Create one to upload your first image.</Empty> : (
        <div className="overflow-x-auto"><table className="table"><thead><tr><th>Case</th><th>Reference</th><th>Status</th><th>Analyses</th><th>Latest result</th><th>Created</th></tr></thead><tbody>
          {rows.map(c => <tr key={c.id}><td><Link className="text-teal underline font-semibold" to={`/cases/${c.id}`}>{c.case_code}</Link></td><td>{c.patient_ref || "-"}</td><td><Badge kind={c.status === "open" ? "informational" : c.status === "closed" ? "pending" : "medium"}>{c.status.replace("_", " ")}</Badge></td>
            <td>{c.analysis_count}</td><td>{c.latest?.predicted_label ?? "-"} {c.latest?.confidence != null && <span className="text-mute">({pct(c.latest.confidence)})</span>}</td><td>{fmtDate(c.created_at)}</td></tr>)}
        </tbody></table></div>)}
    </>
  );
}

export function CaseDetail() {
  const { id } = useParams(); const nav = useNavigate();
  const [c, setC] = useState<any>(null); const [analyses, setA] = useState<any[]>([]); const [notes, setN] = useState<any[]>([]); const [note, setNote] = useState(""); const [err, setErr] = useState<string | null>(null);
  const load = useCallback(async () => {
    try { const [cc, aa, nn] = await Promise.all([api(`/api/cases/${id}`), api(`/api/cases/${id}/analyses`), api(`/api/cases/${id}/notes`)]); setC(cc); setA(aa); setN(nn); } catch (e: any) { setErr(e.message); }
  }, [id]);
  useEffect(() => { load(); }, [load]);
  if (err) return <ErrorNote error={err} />;
  if (!c) return <p className="text-mute">Loading…</p>;
  const patch = async (body: any) => { try { await api(`/api/cases/${id}`, { method: "PATCH", json: body }); load(); } catch (e: any) { setErr(e.message); } };
  const addNote = async (e: FormEvent) => { e.preventDefault(); if (!note.trim()) return; await api(`/api/cases/${id}/notes`, { json: { text: note } }); setNote(""); load(); };
  const del = async () => { if (confirm("Delete this case and all of its images and analyses? This cannot be undone.")) { await api(`/api/cases/${id}`, { method: "DELETE" }); nav("/cases"); } };
  return (
    <>
      <PageTitle title={`Case ${c.case_code}`} sub={`Reference ${c.patient_ref || "none"} · ${c.age ?? "age n/a"} · ${c.gender || "gender n/a"}`}
        actions={<div className="flex gap-2"><Link to={`/cases/${id}/new`} className="btn btn-primary">Add image</Link><button className="btn btn-ghost" onClick={del}>Delete</button></div>} />
      <div className="grid md:grid-cols-3 gap-8 text-sm">
        <div><div className="font-semibold">Medical history</div><p className="text-mute whitespace-pre-wrap">{c.medical_history || "-"}</p></div>
        <div><div className="font-semibold">Allergies</div><p className="text-mute whitespace-pre-wrap">{c.allergies || "-"}</p></div>
        <div className="space-y-2"><label className="label" htmlFor="st">Status</label>
          <select id="st" className="input" value={c.status} onChange={e => patch({ status: e.target.value })}><option value="open">Open</option><option value="under_review">Under review</option><option value="closed">Closed</option></select>
          <label className="label" htmlFor="fu">Follow-up reminder</label>
          <input id="fu" type="date" className="input" value={c.follow_up_date ? c.follow_up_date.slice(0, 10) : ""} onChange={e => patch({ follow_up_date: e.target.value ? `${e.target.value}T09:00:00Z` : null })} /></div>
      </div>
      <Section title="Analyses" aside={analyses.length > 1 && <Link className="text-teal underline text-sm" to={`/history?case=${id}`}>Compare analyses</Link>}>
        {analyses.length === 0 ? <Empty>No images yet. Use “Add image” to capture or upload one.</Empty> :
          <div className="overflow-x-auto"><table className="table"><thead><tr><th>Date</th><th>Body location</th><th>Quality</th><th>Top category</th><th>Confidence</th><th>Model</th><th>Review</th><th /></tr></thead><tbody>
            {analyses.map(a => <tr key={a.id}><td>{fmtDate(a.created_at)}</td><td>{a.body_location || "-"}</td><td><Badge kind={a.quality_overall} /></td><td>{a.predicted_label ?? "-"}</td><td>{pct(a.confidence)}</td><td>{a.model_label || "-"}</td><td><Badge kind={a.review_status} /></td><td><Link className="text-teal underline" to={`/analyses/${a.id}`}>Open</Link></td></tr>)}
          </tbody></table></div>}
      </Section>
      <Section title="Clinical notes">
        {notes.length === 0 && <Empty>No notes.</Empty>}
        <ul className="space-y-3 mb-4">{notes.map(n => <li key={n.id} className="text-sm"><span className="font-semibold">{n.author_name}</span> <span className="text-mute">· {fmtDate(n.created_at)}</span><p className="whitespace-pre-wrap">{n.text}</p></li>)}</ul>
        <form onSubmit={addNote} className="flex gap-2 max-w-xl"><input aria-label="New note" className="input" placeholder="Add a note" value={note} onChange={e => setNote(e.target.value)} /><button className="btn btn-ghost">Add note</button></form>
      </Section>
    </>
  );
}
