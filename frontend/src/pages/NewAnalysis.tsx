import { useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, ApiError, form } from "../api";
import { useAuth } from "../auth";
import { Disclaimer, ErrorNote, PageTitle, QualityPanel } from "../components/ui";

type Step = "choose" | "edit" | "check" | "confirm";
const LOCATIONS = ["Face", "Scalp", "Neck", "Chest", "Back", "Abdomen", "Upper arm", "Forearm", "Hand", "Thigh", "Lower leg", "Foot", "Other"];

export default function NewAnalysis() {
  const { id } = useParams(); const nav = useNavigate(); const { user } = useAuth();
  const [step, setStep] = useState<Step>("choose");
  const [source, setSource] = useState<"camera" | "gallery" | "upload">("upload");
  const [bitmap, setBitmap] = useState<HTMLImageElement | null>(null);
  const [rot, setRot] = useState(0);
  const [crop, setCrop] = useState<{ x: number; y: number; w: number; h: number } | null>(null);
  const [blob, setBlob] = useState<Blob | null>(null);
  const [quality, setQuality] = useState<any>(null); const [lesion, setLesion] = useState<any>(null);
  const [loc, setLoc] = useState(""); const [date, setDate] = useState(new Date().toISOString().slice(0, 10));
  const [err, setErr] = useState<string | null>(null); const [busy, setBusy] = useState(false); const [override, setOverride] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null); const video = useRef<HTMLVideoElement>(null); const stream = useRef<MediaStream | null>(null);
  const [camOn, setCamOn] = useState(false); const drag = useRef<{ x: number; y: number } | null>(null);

  const stopCam = () => { stream.current?.getTracks().forEach(t => t.stop()); stream.current = null; setCamOn(false); };
  useEffect(() => stopCam, []);

  const loadFile = (f: File, src: typeof source) => {
    setErr(null); setSource(src);
    const url = URL.createObjectURL(f); const img = new Image();
    img.onload = () => { setBitmap(img); setRot(0); setCrop(null); setStep("edit"); };
    img.onerror = () => setErr("That file could not be read as an image.");
    img.src = url;
  };
  const startCam = async () => {
    setErr(null);
    try {
      stream.current = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 1920 } } });
      setCamOn(true); setTimeout(() => { if (video.current) { video.current.srcObject = stream.current; video.current.play(); } }, 0);
    } catch { setErr("Camera unavailable. Camera access needs HTTPS or localhost and your permission. You can pick a photo instead."); }
  };
  const snap = () => {
    const v = video.current!; const c = document.createElement("canvas"); c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d")!.drawImage(v, 0, 0);
    c.toBlob(b => { if (b) loadFile(new File([b], "capture.jpg", { type: "image/jpeg" }), "camera"); stopCam(); }, "image/jpeg", 0.95);
  };

  // draw the edit canvas (rotation applied; crop rectangle overlay)
  const dims = () => bitmap ? (rot % 180 === 0 ? [bitmap.naturalWidth, bitmap.naturalHeight] : [bitmap.naturalHeight, bitmap.naturalWidth]) : [0, 0];
  const draw = (c: HTMLCanvasElement, withBox: boolean) => {
    if (!bitmap) return; const [w, h] = dims(); c.width = w; c.height = h; const g = c.getContext("2d")!;
    g.save(); g.translate(w / 2, h / 2); g.rotate((rot * Math.PI) / 180); g.drawImage(bitmap, -bitmap.naturalWidth / 2, -bitmap.naturalHeight / 2); g.restore();
    if (withBox && crop) { g.fillStyle = "rgba(0,0,0,.45)"; g.fillRect(0, 0, w, h); g.clearRect(crop.x, crop.y, crop.w, crop.h);
      g.save(); g.beginPath(); g.rect(crop.x, crop.y, crop.w, crop.h); g.clip(); g.translate(w / 2, h / 2); g.rotate((rot * Math.PI) / 180); g.drawImage(bitmap, -bitmap.naturalWidth / 2, -bitmap.naturalHeight / 2); g.restore();
      g.strokeStyle = "#fff"; g.lineWidth = Math.max(2, w / 300); g.strokeRect(crop.x, crop.y, crop.w, crop.h); }
  };
  useEffect(() => { if (step === "edit" && canvas.current) draw(canvas.current, true); });
  const pos = (e: React.PointerEvent) => { const r = canvas.current!.getBoundingClientRect(); return { x: ((e.clientX - r.left) / r.width) * canvas.current!.width, y: ((e.clientY - r.top) / r.height) * canvas.current!.height }; };

  const exportBlob = async (): Promise<Blob> => {
    const [w, h] = dims(); const full = document.createElement("canvas"); draw(full, false);
    const out = document.createElement("canvas"); const r = crop && crop.w > 20 && crop.h > 20 ? crop : { x: 0, y: 0, w, h };
    const scale = Math.min(1, 2400 / Math.max(r.w, r.h)); out.width = Math.round(r.w * scale); out.height = Math.round(r.h * scale);
    out.getContext("2d")!.drawImage(full, r.x, r.y, r.w, r.h, 0, 0, out.width, out.height);
    return new Promise((res, rej) => out.toBlob(b => b ? res(b) : rej(new Error("export failed")), "image/jpeg", 0.92));
  };

  const runCheck = async () => {
    setBusy(true); setErr(null);
    try {
      const b = await exportBlob(); setBlob(b);
      const fd = new FormData(); fd.append("image", b, "capture.jpg");
      const r = await form("/api/quality/check", fd); setQuality(r.quality); setLesion(r.lesion); setStep("check");
    } catch (e: any) { setErr(e.message); } finally { setBusy(false); }
  };
  const submit = async () => {
    if (!blob) return; setBusy(true); setErr(null);
    const fd = new FormData(); fd.append("image", blob, "capture.jpg"); fd.append("body_location", loc); fd.append("image_source", source);
    fd.append("capture_date", new Date(date).toISOString()); if (override) fd.append("override_quality", "true");
    try { const r = await form(`/api/cases/${id}/analyses`, fd); nav(`/analyses/${r.id}`); }
    catch (e: any) { if (e instanceof ApiError && e.body?.quality) { setQuality(e.body.quality); setStep("check"); } setErr(e.message); } finally { setBusy(false); }
  };

  const steps: [Step, string][] = [["choose", "Capture"], ["edit", "Crop & rotate"], ["check", "Quality check"], ["confirm", "Confirm & analyse"]];
  const poor = quality?.overall === "poor"; const canOverride = user!.role !== "patient";
  return (
    <>
      <PageTitle title="Add an image" sub="Good light, in focus, lesion centred and filling a fair part of the frame." />
      <div className="mb-6 rounded-2xl border border-cyan-100 bg-white p-4 sm:p-5 shadow-sm">
      <ol className="flex flex-wrap gap-x-6 gap-y-2 text-sm" aria-label="Progress">{steps.map(([s, l], i) => <li key={s} className={s === step ? "font-semibold text-teal" : "text-mute"} aria-current={s === step ? "step" : undefined}>{i + 1}. {l}</li>)}</ol>
      <ErrorNote error={err} />

      {step === "choose" && (
        <div className="grid md:grid-cols-2 gap-8">
          <div>
            <h2 className="text-lg font-semibold mb-2">Use the camera</h2>
            {camOn ? <div><video ref={video} playsInline muted className="w-full rounded-md bg-black max-h-[60vh]" /><div className="flex gap-2 mt-3"><button className="btn btn-primary" onClick={snap}>Take photo</button><button className="btn btn-ghost" onClick={stopCam}>Cancel</button></div></div>
              : <button className="btn btn-primary" onClick={startCam}>Open camera</button>}
            <label className="btn btn-ghost mt-3 cursor-pointer">Take with phone camera app<input type="file" accept="image/*" capture="environment" className="sr-only" onChange={e => e.target.files?.[0] && loadFile(e.target.files[0], "camera")} /></label>
          </div>
          <div>
            <h2 className="text-lg font-semibold mb-2">Choose an existing photo</h2>
            <label className="btn btn-ghost cursor-pointer">Pick from gallery<input type="file" accept="image/jpeg,image/png,image/webp" className="sr-only" onChange={e => e.target.files?.[0] && loadFile(e.target.files[0], "gallery")} /></label>
            <label className="btn btn-ghost ml-2 cursor-pointer">Upload a file<input type="file" accept="image/jpeg,image/png,image/webp" className="sr-only" onChange={e => e.target.files?.[0] && loadFile(e.target.files[0], "upload")} /></label>
            <p className="text-sm text-mute mt-3">JPEG, PNG or WebP, up to 15 MB. Location data (EXIF) is removed on upload.</p>
          </div>
        </div>)}

      {step === "edit" && bitmap && (
        <div>
          <p className="text-sm text-mute mb-2">Drag on the image to crop around the lesion. Rotate if the orientation is wrong.</p>
          <canvas ref={canvas} className="max-w-full max-h-[60vh] rounded-md border border-line touch-none cursor-crosshair"
            onPointerDown={e => { drag.current = pos(e); setCrop({ ...pos(e), w: 0, h: 0 }); (e.target as HTMLElement).setPointerCapture(e.pointerId); }}
            onPointerMove={e => { if (!drag.current) return; const p = pos(e); setCrop({ x: Math.min(p.x, drag.current.x), y: Math.min(p.y, drag.current.y), w: Math.abs(p.x - drag.current.x), h: Math.abs(p.y - drag.current.y) }); }}
            onPointerUp={() => (drag.current = null)} />
          <div className="flex flex-wrap gap-2 mt-3">
            <button className="btn btn-ghost" onClick={() => { setRot((rot + 270) % 360); setCrop(null); }}>Rotate left</button>
            <button className="btn btn-ghost" onClick={() => { setRot((rot + 90) % 360); setCrop(null); }}>Rotate right</button>
            <button className="btn btn-ghost" onClick={() => setCrop(null)}>Reset crop</button>
            <button className="btn btn-ghost" onClick={() => setStep("choose")}>Choose another</button>
            <button className="btn btn-primary" disabled={busy} onClick={runCheck}>{busy ? "Checking…" : "Check image quality"}</button>
          </div>
        </div>)}

      {step === "check" && quality && (
        <div className="grid md:grid-cols-2 gap-8">
          <div>{blob && <img alt="Prepared image" className="rounded-md border border-line max-h-[50vh]" src={URL.createObjectURL(blob)} />}
            {lesion && <p className="text-sm text-mute mt-2">{lesion.confident ? `${lesion.n_lesions} lesion area(s) located.` : "No lesion could be located automatically."}</p>}</div>
          <div><QualityPanel q={quality} />
            {poor && <div className="mt-4 bg-danger-tint text-danger text-sm rounded-md p-3">This image is too low quality for analysis. Retake it using the tips above.</div>}
            <div className="flex flex-wrap gap-2 mt-4"><button className="btn btn-ghost" onClick={() => setStep("choose")}>Retake</button><button className="btn btn-ghost" onClick={() => setStep("edit")}>Re-crop</button>
              <button className="btn btn-primary" disabled={poor && !canOverride} onClick={() => setStep("confirm")}>{poor ? "Continue anyway (clinician)" : "Looks good, continue"}</button></div>
            {poor && canOverride && <label className="flex gap-2 text-sm mt-3"><input type="checkbox" checked={override} onChange={e => setOverride(e.target.checked)} />I confirm this image is clinically usable despite the quality warning.</label>}
          </div>
        </div>)}

      {step === "confirm" && (
        <div className="max-w-md space-y-4">
          <div><label className="label" htmlFor="loc">Body location</label><select id="loc" className="input" value={loc} onChange={e => setLoc(e.target.value)}><option value="">Not specified</option>{LOCATIONS.map(l => <option key={l}>{l}</option>)}</select></div>
          <div><label className="label" htmlFor="dt">Date the photo was taken</label><input id="dt" type="date" className="input" value={date} max={new Date().toISOString().slice(0, 10)} onChange={e => setDate(e.target.value)} /></div>
          <Disclaimer />
          <div className="flex gap-2"><button className="btn btn-ghost" onClick={() => setStep("check")}>Back</button>
            <button className="btn btn-primary" disabled={busy || (poor && !override)} onClick={submit}>{busy ? "Analysing…" : "Upload and analyse"}</button></div>
        </div>)}
      </div>
    </>
  );
}
