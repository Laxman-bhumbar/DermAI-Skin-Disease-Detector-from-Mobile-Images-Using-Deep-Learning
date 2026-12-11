import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { useAuth } from "../auth";
import { Badge, BarChart, DonutChart, Disclaimer, Empty, ErrorNote, fmtDate, LineChart, PageTitle, pct, Section, Stat } from "../components/ui";

const EP: Record<string, string> = { patient: "user", clinician: "clinician", researcher: "research", ml_engineer: "ml", admin: "admin" };

function RecentTable({ rows }: { rows: any[] }) {
  if (!rows?.length) return <Empty>No analyses yet.</Empty>;
  return (
    <div className="overflow-x-auto"><table className="table"><thead><tr><th>Date</th><th>Case</th><th>Top category</th><th>Confidence</th><th>Quality</th><th>Review</th><th /></tr></thead><tbody>
      {rows.map(r => (<tr key={r.id}><td>{fmtDate(r.created_at)}</td><td>{r.case_code}</td><td>{r.predicted_label ?? <span className="text-mute">no prediction</span>}</td><td className="tabular-nums">{pct(r.confidence)}</td>
        <td><Badge kind={r.quality_overall || "pending"} /></td><td><Badge kind={r.review_status} /></td><td><Link className="text-teal underline" to={`/analyses/${r.id}`}>Open</Link></td></tr>))}
    </tbody></table></div>
  );
}

export default function Dashboard() {
  const { user } = useAuth(); const role = user!.role;
  const [d, setD] = useState<any>(null); const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api(`/api/dashboard/${EP[role]}`).then(setD).catch(e => setErr(e.message)); }, [role]);
  if (err) return <ErrorNote error={err} />;
  if (!d) return <p className="text-mute">Loading…</p>;
  const hist = d.history ?? [];
  return (
    <>
      <PageTitle title={`Hello, ${user!.full_name || user!.email.split("@")[0]}`} sub={role === "researcher" ? "De-identified aggregate view" : undefined}
        actions={(role === "patient" || role === "clinician") && <Link to="/cases" className="btn btn-primary">Start a new analysis</Link>} />
      <div className="dashboard-welcome mb-6 rounded-2xl border border-cyan-100 bg-white px-6 py-5 shadow-sm flex flex-wrap items-center justify-between gap-4">
        <div><div className="eyebrow">YOUR SKIN IMAGE WORKSPACE</div><p className="text-sm text-slate-600 mt-1">Manage consultation cases, review image analyses and keep your records organized.</p></div>
        <div className="flex items-center gap-2 text-xs font-semibold text-emerald-700 bg-emerald-50 rounded-full px-3 py-2"><span className="w-2 h-2 rounded-full bg-emerald-500"/> Workspace ready</div>
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 mb-8">
        {role === "patient" && <><Stat label="Cases" value={d.cases} /><Stat label="Analyses" value={d.analyses} /><Stat label="Unread notifications" value={d.unread_notifications} /><Stat label="Mean confidence" value={pct(d.mean_confidence)} /></>}
        {role === "clinician" && <><Stat label="Total cases" value={d.total_cases} /><Stat label="Need review" value={d.cases_requiring_review} /><Stat label="Analyses" value={d.total_analyses} /><Stat label="Mean confidence" value={pct(d.mean_confidence)} /></>}
        {role === "researcher" && <><Stat label="Analyses" value={d.n_analyses} /><Stat label="Mean confidence" value={pct(d.mean_confidence)} /></>}
        {role === "admin" && <><Stat label="Registered users" value={d.registered_users} /><Stat label="Total analyses" value={d.total_analyses} /><Stat label="Failed logins (24h)" value={d.failed_logins_24h} /><Stat label="Mean confidence" value={pct(d.mean_confidence)} /></>}
        {role === "ml_engineer" && <><Stat label="Models" value={d.models.length} /><Stat label="Median inference" value={d.inference_ms.median ? `${Math.round(d.inference_ms.median)} ms` : "-"} /><Stat label="p95 inference" value={d.inference_ms.p95 ? `${Math.round(d.inference_ms.p95)} ms` : "-"} /><Stat label="PyTorch" value={d.pytorch_available ? "available" : "missing"} /></>}
      </div>

      {role === "clinician" && <Section title="Review queue" aside={<span className="text-sm text-mute">low-confidence results awaiting a clinician</span>}><RecentTable rows={d.review_queue} /></Section>}
      {(role === "patient" || role === "clinician") && <Section title="Recent analyses"><RecentTable rows={role === "clinician" ? d.recent_cases : d.recent} /></Section>}
      {role === "patient" && hist.length > 0 && <Section title="Prediction confidence over time"><LineChart labels={hist.map((h: any) => h.date)} series={[{ label: "confidence", data: hist.map((h: any) => h.confidence) }]} /></Section>}
      {role !== "ml_engineer" && (
        <Section title="Distributions">
          <div className="grid md:grid-cols-3 gap-8">
            <div><h3 className="font-semibold mb-2">Predicted categories</h3><DonutChart title="Predicted categories" data={d.disease_distribution} /></div>
            <div><h3 className="font-semibold mb-2">Image quality</h3><DonutChart title="Image quality" data={d.quality_distribution} /></div>
            <div><h3 className="font-semibold mb-2">Confidence histogram</h3><BarChart title="Confidence" data={{ labels: d.confidence_histogram.map((_: number, i: number) => `${i * 10}-${i * 10 + 10}%`), values: d.confidence_histogram }} /></div>
          </div>
        </Section>)}
      {role === "researcher" && <Section title="Cohort"><div className="grid md:grid-cols-3 gap-8"><div><h3 className="font-semibold mb-2">Age bands</h3><BarChart data={d.age_bands} /></div><div><h3 className="font-semibold mb-2">By month</h3><BarChart data={d.analyses_by_month} /></div><div><h3 className="font-semibold mb-2">Body location</h3><BarChart horizontal data={d.body_location} /></div></div></Section>}
      {role === "admin" && <Section title="Platform"><div className="grid md:grid-cols-2 gap-8"><div><h3 className="font-semibold mb-2">Model usage</h3><BarChart horizontal data={d.model_usage} /></div><div><h3 className="font-semibold mb-2">System activity (14 days)</h3><BarChart data={d.system_activity_14d} /></div></div></Section>}
      {role === "clinician" && d.active_model && <Section title="Active model"><p className="text-sm">{d.active_model.version} · {d.active_model.arch} · test macro-F1 {d.active_model.metrics?.test_macro_f1?.toFixed?.(3) ?? "n/a"} (held-out split of the research dataset, not a clinical performance claim)</p></Section>}
      {role === "ml_engineer" && <Section title="Models"><div className="overflow-x-auto"><table className="table"><thead><tr><th>Version</th><th>Architecture</th><th>Macro-F1</th><th>Balanced acc.</th><th>ECE</th><th>Active</th></tr></thead><tbody>{d.models.map((m: any) => <tr key={m.id}><td>{m.version}</td><td>{m.arch}</td><td>{m.test_macro_f1?.toFixed?.(3)}</td><td>{m.test_balanced_accuracy?.toFixed?.(3)}</td><td>{m.test_ece?.toFixed?.(3)}</td><td>{m.is_active ? <Badge kind="completed">active</Badge> : ""}</td></tr>)}</tbody></table></div></Section>}
      <div className="mt-10"><Disclaimer /></div>
    </>
  );
}
