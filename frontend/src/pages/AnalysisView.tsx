import { FormEvent, useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, download } from "../api";
import { useAuth } from "../auth";
import { AuthImage, Badge, Disclaimer, ErrorNote, fmtDate, PageTitle, pct, QualityPanel, Section, TopN } from "../components/ui";

const PANELS: [string, string][] = [["original", "Original"], ["processed", "Preprocessed"], ["overlay", "Lesion outline"], ["mask", "Lesion mask"], ["gradcam", "Grad-CAM"], ["gradcam_pp", "Grad-CAM++"], ["saliency", "Saliency"], ["attention", "Attention map"]];

export default function AnalysisView() {
  const { id } = useParams(); const { user } = useAuth();
  const [a, setA] = useState<any>(null); const [err, setErr] = useState<string | null>(null);
  const [left, setLeft] = useState("original"); const [right, setRight] = useState("gradcam"); const [mix, setMix] = useState(50);
  const [rv, setRv] = useState({ status: "confirmed", label: "", comment: "", escalate: false });
  const load = useCallback(() => api(`/api/analyses/${id}`).then(d => { setA(d); if (!d.artifacts.includes("gradcam")) setRight("overlay"); }).catch(e => setErr(e.message)), [id]);
  useEffect(() => { load(); }, [load]);
  if (err) return <ErrorNote error={err} />;
  if (!a) return <p className="text-mute">Loading…</p>;
  const avail = PANELS.filter(([k]) => a.artifacts.includes(k)); const url = (k: string) => `/api/analyses/${id}/artifact/${k}`;
  const review = async (e: FormEvent) => { e.preventDefault(); try { await api(`/api/analyses/${id}/review`, { method: "PATCH", json: { status: rv.status, clinician_label: rv.label || null, comment: rv.comment, escalate: rv.escalate } }); load(); } catch (x: any) { setErr(x.message); } };
  const reanalyze = async () => { try { const r = await api(`/api/analyses/${id}/reanalyze`, { method: "POST" }); window.location.assign(`/analyses/${r.id}`); } catch (x: any) { setErr(x.message); } };
  const risk = a.risk ?? {};
  return (
    <>
      <PageTitle title={`Analysis · ${a.case_code}`} sub={`${fmtDate(a.created_at)} · model ${a.model_label || "none"} · ${a.image.body_location || "location not recorded"}`}
        actions={<div className="flex flex-wrap gap-2"><Link className="btn btn-ghost" to={`/cases/${a.case_id}`}>Back to case</Link>
          {["pdf", "json", "csv"].map(f => <button key={f} className="btn btn-ghost" onClick={() => download(`/api/analyses/${id}/report.${f}`, `dermai_${a.case_code}.${f}`)}>{f.toUpperCase()}</button>)}</div>} />

      <div className="mb-6 rounded-2xl border border-cyan-100 bg-white px-5 py-4 shadow-sm flex flex-wrap items-center justify-between gap-3">
        <div><div className="eyebrow">ANALYSIS REPORT</div><p className="text-sm text-slate-600 mt-1">Image quality, lesion visualization and model output for this uploaded image.</p></div>
        <Badge kind={a.status}>{a.status === "completed" ? "Model analysis complete" : a.status === "no_model" ? "Image report · model not active" : "Analysis issue"}</Badge>
      </div>
      <div className="grid lg:grid-cols-5 gap-6">
        {/* The comparison strip: any two views of the same image, blended with a slider */}
        <div className="lg:col-span-3">
          <div className="relative rounded-2xl overflow-hidden border border-slate-200 bg-slate-950 aspect-square max-w-xl shadow-sm">
            <AuthImage path={url(left)} alt={`${left} view`} className="absolute inset-0 w-full h-full object-contain" />
            <div className="absolute inset-0" style={{ clipPath: `inset(0 0 0 ${mix}%)` }}><AuthImage path={url(right)} alt={`${right} view`} className="w-full h-full object-contain bg-black" /></div>
            <div className="absolute top-0 bottom-0 w-0.5 bg-white shadow" style={{ left: `${mix}%` }} aria-hidden />
          </div>
          <label className="block max-w-xl mt-3"><span className="sr-only">Compare views</span><input type="range" min={0} max={100} value={mix} onChange={e => setMix(+e.target.value)} className="w-full accent-teal" /></label>
          <div className="flex flex-wrap gap-4 mt-1 text-sm max-w-xl">
            <label>Left <select className="input inline-block w-auto ml-1" value={left} onChange={e => setLeft(e.target.value)}>{avail.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
            <label>Right <select className="input inline-block w-auto ml-1" value={right} onChange={e => setRight(e.target.value)}>{avail.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
          </div>
          <p className="text-xs text-mute mt-2 max-w-xl">Heat-maps show which regions influenced the model. They are not proof of clinical correctness.
            {a.explainability?.lesion_overlap_top20 != null && ` ${pct(a.explainability.lesion_overlap_top20)} of the strongest attention fell inside the detected lesion.`}</p>
        </div>

        <div className="lg:col-span-2 space-y-5 bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          {a.status === "completed" ? <div>
            <div className="text-sm text-mute">Top-ranked category</div>
            <div className="font-serif text-3xl font-semibold">{a.predicted_condition}</div>
            <div className="text-sm mt-1">Calibrated confidence <span className="font-semibold tabular-nums">{pct(a.confidence)}</span>{a.uncertainty?.normalized_entropy != null && <span className="text-mute"> · uncertainty {(a.uncertainty.normalized_entropy).toFixed(2)}</span>}</div>
            <div className="mt-4"><TopN items={a.top_n_predictions} /></div>
          </div> : <div className="bg-cyan-50 border border-cyan-100 rounded-xl p-4 text-sm leading-6">{a.status === "no_model" ? "No trained model is active, so no category was predicted. Quality, lesion outline and the report are still available. Ask an ML engineer to train and activate a model." : "Inference failed for this image."}</div>}
          <div><h3 className="font-semibold mb-1">Risk / review</h3>
            {risk.category ? <Badge kind={risk.category === "High Risk" ? "high" : risk.category === "Requires Clinical Review" ? "medium" : "low"}>{risk.category}</Badge> : <span className="text-sm text-mute">Not supported by this dataset/protocol.</span>}
            <ul className="text-sm text-mute mt-2 list-disc pl-5">{(risk.reasons ?? []).map((r: string) => <li key={r}>{r}</li>)}</ul>
            <p className="text-sm mt-2">{risk.recommendation}</p></div>
          <Disclaimer />
        </div>
      </div>

      <Section title="Image quality"><div className="max-w-xl"><QualityPanel q={a.quality} />{a.image_quality?.overridden_by_clinician && <p className="text-sm text-amber mt-2">Quality gate overridden by a clinician.</p>}</div></Section>
      <Section title="Lesion detection"><p className="text-sm">{a.lesion.confident ? `${a.lesion.n_lesions} lesion area(s), covering ${pct(a.lesion.area_fraction)} of the frame. Method: ${a.lesion.method}.` : "No lesion could be located confidently; classification used the whole image."}</p></Section>
      <Section title="Details"><dl className="grid sm:grid-cols-2 gap-x-8 gap-y-1 text-sm max-w-2xl">
        {[["Image", `${a.image.width}×${a.image.height}px, ${Math.round(a.image.bytes / 1024)} KB`], ["Source", a.image.source], ["Inference time", a.inference_ms ? `${Math.round(a.inference_ms)} ms` : "-"], ["Image ID", a.image_id], ["Explainability model", a.explainability?.model ?? "-"], ["Analysis ID", a.id]].map(([k, v]) => <div key={k} className="flex justify-between border-b border-line/60 py-1"><dt className="text-mute">{k}</dt><dd className="text-right break-all">{v}</dd></div>)}</dl>
        <button className="btn btn-ghost mt-4" onClick={reanalyze}>Re-analyse with the current model (follow-up)</button></Section>

      <Section title="Clinician review" aside={<Badge kind={a.review_status} />}>
        {a.review_status !== "pending" && <p className="text-sm mb-3">Label: <b>{a.clinician_label ?? "-"}</b>. {a.review_comment}</p>}
        {user!.role === "clinician" || user!.role === "admin" ? (user!.role === "clinician" &&
          <form onSubmit={review} className="grid sm:grid-cols-2 gap-3 max-w-2xl">
            <div><label className="label" htmlFor="rs">Decision</label><select id="rs" className="input" value={rv.status} onChange={e => setRv({ ...rv, status: e.target.value })}><option value="confirmed">Agree with the AI suggestion</option><option value="disagreed">Disagree</option><option value="pending">Mark pending</option></select></div>
            <div><label className="label" htmlFor="rl">Your label (optional)</label><input id="rl" className="input" value={rv.label} onChange={e => setRv({ ...rv, label: e.target.value })} /></div>
            <div className="sm:col-span-2"><label className="label" htmlFor="rc">Comment</label><textarea id="rc" className="input" rows={2} value={rv.comment} onChange={e => setRv({ ...rv, comment: e.target.value })} /></div>
            <label className="flex gap-2 text-sm sm:col-span-2"><input type="checkbox" checked={rv.escalate} onChange={e => setRv({ ...rv, escalate: e.target.checked })} />Escalate: ask the patient to arrange professional follow-up</label>
            <div><button className="btn btn-primary">Save review</button></div></form>) : <p className="text-sm text-mute">A clinician has not reviewed this analysis yet.</p>}
      </Section>
    </>
  );
}
