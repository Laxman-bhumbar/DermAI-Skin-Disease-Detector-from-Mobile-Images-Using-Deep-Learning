import { FormEvent, ReactNode, useEffect, useState } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { setTokens } from "../api";
import { useAuth } from "../auth";
import { ErrorNote } from "../components/ui";

function Shell({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="auth-shell min-h-screen grid lg:grid-cols-[1.02fr_.98fr]">
      <section className="auth-hero text-white p-8 sm:p-12 lg:p-16 flex flex-col justify-between min-h-[330px] lg:min-h-screen">
        <Link to="/login" className="inline-flex items-center gap-3 w-fit"><span className="brand-mark">✳</span><span className="font-semibold text-2xl tracking-tight">DermAI</span></Link>
        <div className="max-w-xl my-10">
          <span className="eyebrow text-teal-100">AI-ASSISTED SKIN HEALTH</span>
          <h2 className="font-sans text-4xl sm:text-5xl font-bold leading-tight mt-5">A clearer picture of your <span className="text-cyan-300">skin health.</span></h2>
          <p className="text-white/75 leading-7 mt-5 max-w-lg">Organize skin images and explore AI-assisted image quality checks and analysis in one thoughtful workspace.</p>
          <div className="auth-visual mt-8 max-w-md"><div className="flex items-center justify-between text-xs text-white/80"><span>◉ Skin image workspace</span><span className="text-emerald-300">● Ready</span></div><div className="skin-art"><div className="skin-face"><i/><i/><b/></div><span className="scan-line"/></div><div className="flex justify-between text-xs text-white/75"><span>Privacy-minded workflow</span><span>Image review</span></div></div>
        </div>
        <p className="text-xs text-white/55">Use public or de-identified images only. DermAI does not provide a medical diagnosis.</p>
      </section>
      <section className="p-6 sm:p-10 lg:p-16 flex items-center bg-white"><div className="w-full max-w-lg mx-auto"><div className="mb-8"><span className="eyebrow">WELCOME TO DERMAI</span><h1 className="text-3xl sm:text-4xl font-bold mt-2">{title}</h1><p className="text-slate-500 mt-2">Secure access to your skin-image workspace.</p></div>{children}</div></section>
    </div>
  );
}

export function Login() {
  const { user, login } = useAuth(); const nav = useNavigate();
  const [email, setEmail] = useState(""); const [pw, setPw] = useState(""); const [err, setErr] = useState<string | null>(null); const [busy, setBusy] = useState(false);
  if (user) return <Navigate to="/" replace />;
  const submit = async (e: FormEvent) => { e.preventDefault(); setBusy(true); setErr(null); try { await login(email, pw); nav("/"); } catch (x: any) { setErr(x.message); } finally { setBusy(false); } };
  return (
    <Shell title="Sign in">
      <form onSubmit={submit} className="space-y-4">
        <div><label className="label" htmlFor="e">Email</label><input id="e" className="input" type="email" autoComplete="username" required value={email} onChange={e => setEmail(e.target.value)} /></div>
        <div><label className="label" htmlFor="p">Password</label><input id="p" className="input" type="password" autoComplete="current-password" required value={pw} onChange={e => setPw(e.target.value)} /></div>
        <ErrorNote error={err} />
        <button className="btn btn-primary w-full" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>
        <a className="btn btn-ghost w-full" href="/api/auth/oauth/google/login">Continue with Google</a>
        <p className="text-sm text-mute">New here? <Link className="underline text-teal" to="/register">Create an account</Link></p>
      </form>
    </Shell>
  );
}

export function Register() {
  const { user, register } = useAuth(); const nav = useNavigate();
  const [f, setF] = useState({ name: "", email: "", pw: "", requested_role: "patient" }); const [err, setErr] = useState<string | null>(null); const [busy, setBusy] = useState(false);
  if (user) return <Navigate to="/" replace />;
  const submit = async (e: FormEvent) => { e.preventDefault(); setErr(null); setBusy(true); try { await register(f.email, f.pw, f.name, f.requested_role); nav("/"); } catch (x: any) { setErr(x.message); } finally { setBusy(false); } };
  return (
    <Shell title="Create your account">
      <form onSubmit={submit} className="space-y-4">
        <div><label className="label" htmlFor="n">Name</label><input id="n" className="input" value={f.name} onChange={e => setF({ ...f, name: e.target.value })} /></div>
        <div><label className="label" htmlFor="e">Email</label><input id="e" className="input" type="email" required value={f.email} onChange={e => setF({ ...f, email: e.target.value })} /></div>
        <fieldset><legend className="label">Choose your role</legend><div className="role-grid">
          {[
            ["patient", "♡", "Patient", "Upload images and track your analysis history."],
            ["ml_engineer", "⌁", "ML Engineer", "Work on model performance and technical evaluation."],
            ["clinician", "⚕", "Dermatologist / Clinician", "Review cases and provide clinical expertise."],
            ["researcher", "⌕", "Medical Researcher", "Explore research data and contribute to studies."],
          ].map(([value, icon, label, desc]) => <button type="button" key={value} onClick={() => setF({ ...f, requested_role: value })} className={`role-option ${f.requested_role === value ? "selected" : ""}`} aria-pressed={f.requested_role === value}>
            <span className="role-icon">{icon}</span><span className="role-copy"><b>{label}</b><small>{desc}</small></span><span className="role-check">{f.requested_role === value ? "✓" : ""}</span>
          </button>)}
        </div><p className="text-xs text-mute mt-2">Professional roles are saved as a request. An administrator must approve and assign access before those tools become available.</p></fieldset>
        <div><label className="label" htmlFor="p">Password</label><input id="p" className="input" type="password" required autoComplete="new-password" value={f.pw} onChange={e => setF({ ...f, pw: e.target.value })} />
          <p className="text-xs text-mute mt-1">At least 10 characters with upper case, lower case and a digit.</p></div>
        <ErrorNote error={err} />
        <button className="btn btn-primary w-full" disabled={busy}>{busy ? "Creating account…" : "Create account"}</button>
        <p className="text-sm text-mute">Already registered? <Link className="underline text-teal" to="/login">Sign in</Link></p>
        <p className="text-xs text-mute">Clinician, researcher and ML accounts are created by an administrator.</p>
      </form>
    </Shell>
  );
}

/** Landing page for the optional Google flow: the API redirects here with tokens in the URL fragment. */
export function OAuthCallback() {
  useEffect(() => {
    const p = new URLSearchParams(window.location.hash.slice(1));
    if (p.get("access")) { setTokens(p.get("access"), p.get("refresh")); history.replaceState(null, "", "/"); window.location.assign("/"); }
    else window.location.assign("/login");
  }, []);
  return <p className="p-8">Signing you in…</p>;
}
