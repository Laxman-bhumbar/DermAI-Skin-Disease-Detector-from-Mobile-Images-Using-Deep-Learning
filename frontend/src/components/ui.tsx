import { ReactNode, useEffect, useState } from "react";
import { Bar, Doughnut, Line } from "react-chartjs-2";
import { ArcElement, BarElement, CategoryScale, Chart as ChartJS, Legend, LinearScale, LineElement, PointElement, Tooltip } from "chart.js";
import { raw } from "../api";

ChartJS.register(ArcElement, BarElement, CategoryScale, LinearScale, LineElement, PointElement, Tooltip, Legend);
const PALETTE = ["#0E5A5A", "#9A6212", "#5B6B72", "#2E7D5B", "#7A4E7E", "#B3261E", "#3C6E9E", "#8A8F2A"];

export const Disclaimer = () => (
  <p className="text-xs text-mute border-l-2 border-amber pl-3 leading-relaxed max-w-prose">
    AI-assisted screening and decision support. This is not a medical diagnosis. Please have any skin concern evaluated by a qualified healthcare professional.
  </p>
);

const tone: Record<string, string> = {
  good: "bg-ok-tint text-ok", pass: "bg-ok-tint text-ok", acceptable: "bg-amber-tint text-amber", warn: "bg-amber-tint text-amber",
  poor: "bg-danger-tint text-danger", fail: "bg-danger-tint text-danger", informational: "bg-teal-tint text-teal", low: "bg-teal-tint text-teal",
  medium: "bg-amber-tint text-amber", high: "bg-danger-tint text-danger", critical: "bg-danger text-white", pending: "bg-paper text-mute",
  confirmed: "bg-ok-tint text-ok", disagreed: "bg-danger-tint text-danger", completed: "bg-teal-tint text-teal", no_model: "bg-paper text-mute", failed: "bg-danger-tint text-danger",
};
export const Badge = ({ kind, children }: { kind: string; children?: ReactNode }) => (
  <span className={`inline-block rounded px-2 py-0.5 text-xs font-semibold ${tone[kind] ?? "bg-paper text-mute"}`}>{children ?? kind.replace("_", " ")}</span>
);

export const Section = ({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) => (
  <section className="content-section">
    <div className="flex items-baseline justify-between gap-4 mb-4"><h2 className="text-xl font-semibold">{title}</h2>{aside}</div>
    {children}
  </section>
);

export const PageTitle = ({ title, sub, actions }: { title: string; sub?: string; actions?: ReactNode }) => (
  <div className="page-title">
    <div><h1 className="text-3xl font-semibold">{title}</h1>{sub && <p className="text-mute mt-1">{sub}</p>}</div>{actions}
  </div>
);

export const Empty = ({ children }: { children: ReactNode }) => <p className="text-mute py-6 text-sm">{children}</p>;
export const ErrorNote = ({ error }: { error: string | null }) => error ? <p role="alert" className="bg-danger-tint text-danger text-sm rounded-md px-3 py-2 my-3">{error}</p> : null;
export const Stat = ({ label, value }: { label: string; value: ReactNode }) => (
  <div className="stat-card"><div className="stat-icon">✳</div><div><div className="text-3xl font-bold tracking-tight">{value}</div><div className="text-sm text-mute mt-1">{label}</div></div></div>
);

/** Images are protected by the Bearer token, so they are fetched as blobs. */
export function AuthImage({ path, alt, className }: { path: string; alt: string; className?: string }) {
  const [src, setSrc] = useState<string | null>(null);
  const [err, setErr] = useState(false);
  useEffect(() => {
    let url: string | null = null, dead = false;
    raw(path).then(async (r) => { if (!r.ok) throw 0; url = URL.createObjectURL(await r.blob()); if (!dead) setSrc(url); }).catch(() => !dead && setErr(true));
    return () => { dead = true; if (url) URL.revokeObjectURL(url); };
  }, [path]);
  if (err) return <div className={`bg-paper text-mute text-xs flex items-center justify-center ${className}`}>Not available</div>;
  return src ? <img src={src} alt={alt} className={className} /> : <div className={`bg-paper animate-pulse ${className}`} aria-busy />;
}

const entries = (o?: Record<string, number>) => Object.entries(o ?? {});
export function DonutChart({ data, title }: { data?: Record<string, number>; title: string }) {
  const e = entries(data); if (!e.length) return <Empty>No data yet.</Empty>;
  return <div className="max-w-[260px]"><Doughnut aria-label={title} data={{ labels: e.map(x => x[0]), datasets: [{ data: e.map(x => x[1]), backgroundColor: PALETTE }] }} options={{ plugins: { legend: { position: "bottom" } } }} /></div>;
}
export function BarChart({ data, title, horizontal }: { data?: Record<string, number> | { labels: string[]; values: number[]; label?: string }; title?: string; horizontal?: boolean }) {
  const d: any = data; const labels = d?.labels ?? Object.keys(d ?? {}); const values = d?.values ?? Object.values(d ?? {});
  if (!labels.length) return <Empty>No data yet.</Empty>;
  return <Bar aria-label={title} data={{ labels, datasets: [{ label: d?.label ?? title ?? "", data: values, backgroundColor: "#0E5A5A" }] }}
    options={{ indexAxis: horizontal ? "y" : "x", plugins: { legend: { display: false } } }} />;
}
export function LineChart({ labels, series }: { labels: string[]; series: { label: string; data: (number | null)[] }[] }) {
  if (!labels.length) return <Empty>No data yet.</Empty>;
  return <Line data={{ labels, datasets: series.map((s, i) => ({ ...s, borderColor: PALETTE[i], backgroundColor: PALETTE[i], tension: .25 })) }} options={{ scales: { y: { min: 0, max: 1 } } }} />;
}

/** Probability bars for Top-N predictions. */
export function TopN({ items }: { items: { label: string; probability: number }[] }) {
  return <ul className="space-y-2">{items.map((t, i) => (
    <li key={t.label}><div className="flex justify-between text-sm"><span className={i === 0 ? "font-semibold" : ""}>{t.label}</span><span className="tabular-nums">{(t.probability * 100).toFixed(1)}%</span></div>
      <div className="h-1.5 bg-line rounded"><div className={`h-1.5 rounded ${i === 0 ? "bg-teal" : "bg-mute/60"}`} style={{ width: `${t.probability * 100}%` }} /></div></li>))}</ul>;
}

export function QualityPanel({ q }: { q: any }) {
  return (
    <div>
      <div className="flex items-center gap-3 mb-2"><Badge kind={q.overall}>{String(q.overall).toUpperCase()}</Badge><span className="text-sm text-mute">score {q.score}/100</span></div>
      <ul className="divide-y divide-line/70 text-sm">{q.checks.map((c: any) => (
        <li key={c.name} className="py-1.5 flex items-start justify-between gap-3">
          <span><span className="font-semibold">{c.name.replace(/_/g, " ")}</span>{c.status !== "pass" && <span className="block text-mute">{c.message}</span>}</span>
          <Badge kind={c.status} />
        </li>))}</ul>
    </div>
  );
}

export const fmtDate = (s?: string | null) => s ? new Date(s).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "-";
export const pct = (v?: number | null) => v == null ? "-" : `${(v * 100).toFixed(1)}%`;
