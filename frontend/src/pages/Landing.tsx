import { Link, Navigate } from "react-router-dom";
import { useAuth } from "../auth";

const features = [
  ["↥", "Secure image upload", "Upload JPG, JPEG, PNG or WebP images with file validation and privacy-aware storage."],
  ["⌗", "AI-assisted preprocessing", "Standardise orientation, preserve aspect ratio and prepare images for model evaluation."],
  ["◷", "Case history", "Organise consultation cases, review previous analyses and keep records together."],
  ["◇", "Image quality checks", "Review image quality and lesion-localisation results before analysis."],
  ["✧", "Research-ready models", "Track model versions, held-out evaluation metrics and activation status."],
  ["⌘", "Explainable workflow", "View supported visual explanations and downloadable analysis reports."],
];

export default function Landing() {
  const { user, loading } = useAuth();
  if (loading) return <div className="min-h-screen grid place-items-center text-slate-500">Loading DermAI…</div>;
  if (user) return <Navigate to="/dashboard" replace />;
  return (
    <div className="landing min-h-screen">
      <header className="landing-nav">
        <Link to="/" className="brand"><span className="brand-mark">✳</span><span><b>DermAI</b><small>SKIN HEALTH PLATFORM</small></span></Link>
        <nav className="hidden md:flex items-center gap-7 text-sm text-slate-600">
          <a href="#features">Features</a><a href="#how">How it works</a><a href="#technology">Technology</a><a href="#privacy">Privacy &amp; AI</a>
        </nav>
        <div className="flex items-center gap-2"><Link to="/register" className="btn btn-ghost hidden sm:inline-flex">Role portals</Link><Link to="/login" className="btn btn-primary">Sign in / Register</Link></div>
      </header>
      <main>
        <section className="landing-hero">
          <div className="landing-hero-copy">
            <span className="eyebrow">AI-ASSISTED SKIN IMAGE WORKSPACE</span>
            <h1>A clearer picture of your <em>skin health.</em></h1>
            <p>DermAI helps organise skin images, review image quality and explore AI-assisted analysis in one thoughtful, easy-to-use workspace.</p>
            <div className="flex flex-wrap gap-3 mt-7"><Link to="/register" className="btn btn-primary">Create your account <span>↗</span></Link><a href="#how" className="btn btn-ghost">Learn about DermAI</a></div>
            <div className="landing-trust"><span>✓</span> Privacy-minded workflow <span>·</span> Research and decision-support prototype</div>
          </div>
          <div className="landing-visual-wrap">
            <div className="landing-visual">
              <div className="flex justify-between text-sm font-semibold"><span>⌁ Skin image workspace</span><span className="text-emerald-600">● Ready</span></div>
              <div className="landing-scan"><div className="scan-circle"><span>•</span><span>•</span><i></i></div><div className="scan-beam"></div></div>
              <div className="flex justify-between text-xs text-slate-500"><span>Image review</span><span>AI-ready workflow</span></div>
            </div>
            <div className="floating-note note-top">✓ Simple image upload</div><div className="floating-note note-bottom">◇ Privacy-minded design</div>
          </div>
        </section>
        <section id="features" className="landing-section">
          <div className="section-intro"><span className="eyebrow">BUILT FOR A CLEAR WORKFLOW</span><h2>Everything in one place</h2><p>Designed to address common challenges in skin-image workflows, including inconsistent lighting, varied image orientations and non-standardised resolutions.</p></div>
          <div className="feature-grid">{features.map(([icon,title,desc]) => <article className="feature-card" key={title}><span className="feature-icon">{icon}</span><h3>{title}</h3><p>{desc}</p></article>)}</div>
        </section>
        <section id="how" className="landing-section how-section"><div className="section-intro"><span className="eyebrow">A SIMPLE WORKFLOW</span><h2>How DermAI works</h2></div><div className="steps-grid"><div><b>01</b><h3>Create a workspace</h3><p>Register with the role that matches your intended use.</p></div><div><b>02</b><h3>Upload an image</h3><p>Add an image to a case and review quality and preprocessing results.</p></div><div><b>03</b><h3>Review the report</h3><p>When a compatible model is activated, inspect its output and supporting metrics.</p></div></div></section>
        <section id="technology" className="landing-section tech-strip"><div><span className="eyebrow">TECHNOLOGY</span><h2>Research-focused technology stack</h2><p>React · TypeScript · FastAPI · Python · PyTorch · SQLite / PostgreSQL</p></div><Link to="/register" className="btn btn-primary">Explore your workspace</Link></section>
        <section id="privacy" className="landing-section privacy-panel"><div className="feature-icon">◇</div><div><h2>Privacy and responsible AI</h2><p>DermAI is an academic research prototype and does not provide a medical diagnosis. Model predictions are experimental and must not replace assessment by a qualified healthcare professional. Use public or de-identified images only.</p></div></section>
      </main>
      <footer className="landing-footer">© DermAI · Skin image research workspace <span>Research prototype · Not a medical device</span></footer>
    </div>
  );
}
