import { useCallback, useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api } from "../api";
import { AuthImage, Badge, Empty, ErrorNote, fmtDate, PageTitle, pct, Section } from "../components/ui";

export default function History() {
  const [sp] = useSearchParams(); const [rows, setRows] = useState<any[]>([]); const [err, setErr] = useState<string | null>(null);
  const [f, setF] = useState({ from: "", to: "", label: "", model: "" }); const [sel, setSel] = useState<string[]>([]); const [cmp, setCmp] = useState<any>(null);
  const load = useCallback(() => {
    const p = new URLSearchParams(); const c = sp.get("case"); if (c) p.set("case_id", c);
    if (f.from) p.set("date_from", `${f.from}T00:00:00`); if (f.to) p.set("date_to", `${f.to}T23:59:59`); if (f.label) p.set("label", f.label); if (f.model) p.set("model", f.model);
    api(`/api/analyses?${p}`).then(setRows).catch(e => setErr(e.message));
  }, [f, sp]);
  useEffect(() => { load(); }, [load]);
  const toggle = (id: string) => setSel(s => s.includes(id) ? s.filter(x => x !== id) : [...s, id].slice(-2));
  const compare = async () => { setErr(null); try { setCmp(await api("/api/analyses/compare", { json: { a: sel[0], b: sel[1] } })); } catch (e: any) { setErr(e.message); setCmp(null); } };
  const labels = Array.from(new Set(rows.map(r => r.predicted_label).filter(Boolean)));
  return (
    <>
      <PageTitle title="History & comparison" sub="Filter past analyses and compare two images of the same case." />
      <div className="flex flex-wrap gap-3 mb-4 items-end">
        <div><label className="label" htmlFor="f1">From</label><input id="f1" type="date" className="input" value={f.from} onChange={e => setF({ ...f, from: e.target.value })} /></div>
        <div><label className="label" htmlFor="f2">To</label><input id="f2" type="date" className="input" value={f.to} onChange={e => setF({ ...f, to: e.target.value })} /></div>
        <div><label className="label" htmlFor="f3">Category</label><select id="f3" className="input" value={f.label} onChange={e => setF({ ...f, label: e.target.value })}><option value="">All</option>{labels.map(l => <option key={l}>{l}</option>)}</select></div>
        <div><label className="label" htmlFor="f4">Model version</label><input id="f4" className="input w-28" placeholder="e.g. v2" value={f.model} onChange={e => setF({ ...f, model: e.target.value })} /></div>
        <button className="btn btn-primary" disabled={sel.length !== 2} onClick={compare}>Compare selected ({sel.length}/2)</button>
      </div>
      <ErrorNote error={err} />
      {rows.length === 0 ? <Empty>No analyses match.</Empty> : <div className="overflow-x-auto"><table className="table"><thead><tr><th /><th>Date</th><th>Case</th><th>Category</th><th>Confidence</th><th>Model</th><th>Quality</th><th /></tr></thead><tbody>
        {rows.map(r => <tr key={r.id}><td><input type="checkbox" aria-label={`Select analysis ${r.case_code}`} checked={sel.includes(r.id)} onChange={() => toggle(r.id)} /></td><td>{fmtDate(r.created_at)}</td><td>{r.case_code}</td><td>{r.predicted_label ?? "-"}</td><td>{pct(r.confidence)}</td><td>{r.model_label || "-"}</td><td><Badge kind={r.quality_overall || "pending"} /></td><td><Link className="text-teal underline" to={`/analyses/${r.id}`}>Open</Link></td></tr>)}</tbody></table></div>}
      {cmp && <Section title="Comparison">
        <div className="grid sm:grid-cols-2 gap-8">{[["Previous", cmp.previous], ["Current", cmp.current]].map(([t, a]: any) => <div key={t}>
          <h3 className="font-semibold mb-2">{t} · {fmtDate(a.created_at)}</h3><AuthImage path={`/api/analyses/${a.id}/artifact/overlay`} alt={`${t} lesion outline`} className="w-full max-w-sm aspect-square object-contain bg-black rounded-md" />
          <p className="text-sm mt-2">{a.predicted_condition ?? "No prediction"} {a.confidence != null && `(${pct(a.confidence)})`} · {a.model_label || "no model"}</p></div>)}</div>
        <ul className="text-sm mt-4 space-y-1"><li>{cmp.comparison.days_between} days apart. Prediction {cmp.comparison.prediction_changed ? <b>changed</b> : "unchanged"}; model {cmp.comparison.model_changed ? "differs" : "same"}.</li>
          {cmp.comparison.confidence_change != null && <li>Confidence change: {(cmp.comparison.confidence_change * 100).toFixed(1)} points.</li>}
          {cmp.comparison.lesion_area_fraction_change != null && <li>Lesion share of frame: {(cmp.comparison.lesion_area_fraction_change * 100).toFixed(1)} points.</li>}
          <li className="text-mute">{cmp.comparison.caveat}</li></ul></Section>}
    </>
  );
}
