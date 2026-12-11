import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { useAuth } from "../auth";
import { Badge, BarChart, Empty, ErrorNote, fmtDate, PageTitle, Section } from "../components/ui";

const f3 = (v: any) => (typeof v === "number" ? v.toFixed(3) : "-");

export default function Models() {
  const { user } = useAuth(); const canManage = user!.role === "ml_engineer" || user!.role === "admin";
  const [rows, setRows] = useState<any[]>([]); const [status, setStatus] = useState<any>(null); const [err, setErr] = useState<string | null>(null); const [ev, setEv] = useState<any>(null); const [conc, setConc] = useState<any>(null);
  const load = useCallback(async () => { try { setRows(await api("/api/models/compare/table")); setStatus(await api("/api/models/status")); } catch (e: any) { setErr(e.message); } }, []);
  useEffect(() => { load(); if (user!.role === "clinician" || canManage) api("/api/models/evaluation/field-concordance").then(setConc).catch(() => {}); }, [load]);
  const act = async (fn: () => Promise<any>) => { setErr(null); try { await fn(); load(); } catch (e: any) { setErr(e.message); } };
  const chart = { labels: rows.map(r => r.version), values: rows.map(r => r.test_macro_f1 ?? 0), label: "Test macro-F1" };
  return (
    <>
      <PageTitle title="Models" sub="Registered model versions, their held-out test metrics, and which one is serving predictions."
        actions={canManage && <div className="flex gap-2"><button className="btn btn-ghost" onClick={() => act(() => api("/api/models/scan", { method: "POST" }))}>Scan for new artifacts</button><button className="btn btn-ghost" onClick={() => act(() => api("/api/models/rollback", { method: "POST" }))}>Roll back</button></div>} />
      <ErrorNote error={err} />
      {status && !status.pytorch_available && <p className="bg-amber-tint text-amber text-sm rounded-md px-3 py-2 mb-4">PyTorch is not installed on the API server, so activated models cannot run predictions until it is (see README).</p>}
      {rows.length === 0 ? <Empty>No models registered. Train a model with the ML scripts, then choose “Scan for new artifacts”.</Empty> : <>
        <div className="overflow-x-auto"><table className="table"><thead><tr><th>Version</th><th>Architecture</th><th>Macro-F1</th><th>Balanced acc.</th><th>Accuracy</th><th>MCC</th><th>AUC (OvR)</th><th>ECE</th><th>Used</th><th>Dataset</th><th /></tr></thead><tbody>
          {rows.map(r => <tr key={r.id}><td className="font-semibold">{r.version} {r.is_active && <Badge kind="completed">active</Badge>}</td><td>{r.arch}{r.kind === "ensemble" && " (ensemble)"}</td><td>{f3(r.test_macro_f1)}</td><td>{f3(r.test_balanced_accuracy)}</td><td>{f3(r.test_accuracy)}</td><td>{f3(r.test_mcc)}</td><td>{f3(r.test_auc_ovr_macro)}</td><td>{f3(r.test_ece)}</td><td>{r.usage_count}</td><td className="text-mute">{r.dataset_version}</td>
            <td className="whitespace-nowrap"><button className="underline text-teal mr-3" onClick={() => api(`/api/models/${r.id}/evaluation`).then(setEv).catch(e => setErr(e.message))}>Details</button>{canManage && !r.is_active && <button className="underline text-teal" onClick={() => act(() => api(`/api/models/${r.id}/activate`, { method: "POST" }))}>Activate</button>}</td></tr>)}</tbody></table></div>
        <p className="text-xs text-mute mt-2">Metrics come from the held-out test split of the research dataset. They do not establish clinical performance on phone photos.</p>
        <Section title="Comparison (test macro-F1)"><div className="max-w-2xl"><BarChart data={chart} /></div></Section></>}
      {ev && <Section title="Per-class evaluation" aside={<button className="underline text-sm" onClick={() => setEv(null)}>Close</button>}>
        <div className="overflow-x-auto"><table className="table"><thead><tr><th>Class</th><th>Precision</th><th>Recall / sens.</th><th>Specificity</th><th>F1</th><th>AUC</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Support</th></tr></thead><tbody>
          {Object.entries<any>(ev.per_class).map(([c, m]) => <tr key={c}><td>{c}</td><td>{f3(m.precision)}</td><td>{f3(m.recall)}</td><td>{f3(m.specificity)}</td><td>{f3(m.f1)}</td><td>{f3(m.auc_ovr)}</td><td>{m.TP}</td><td>{m.FP}</td><td>{m.FN}</td><td>{m.TN}</td><td>{m.support}</td></tr>)}</tbody></table></div>
        <h3 className="font-semibold mt-5 mb-2">Confusion matrix (rows = true, columns = predicted)</h3>
        <div className="overflow-x-auto"><table className="table w-auto"><thead><tr><th />{ev.classes.map((c: string) => <th key={c}>{c}</th>)}</tr></thead><tbody>{ev.confusion_matrix.map((row: number[], i: number) => <tr key={i}><th>{ev.classes[i]}</th>{row.map((v, j) => <td key={j} className={`tabular-nums ${i === j ? "font-semibold bg-teal-tint" : ""}`}>{v}</td>)}</tr>)}</tbody></table></div></Section>}
      {conc && conc.n > 0 && <Section title="Field agreement with clinician labels"><p className="text-sm">{conc.n} reviewed analyses · accuracy {f3(conc.accuracy)} · balanced accuracy {f3(conc.balanced_accuracy)} · macro-F1 {f3(conc.macro_f1)}</p><p className="text-xs text-mute mt-1">{conc.note} Agreement with a reviewing clinician, not histopathology ground truth.</p></Section>}
    </>
  );
}
