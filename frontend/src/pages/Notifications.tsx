import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api";
import { Badge, Empty, ErrorNote, fmtDate, PageTitle } from "../components/ui";

export default function Notifications() {
  const [rows, setRows] = useState<any[]>([]); const [err, setErr] = useState<string | null>(null);
  const load = useCallback(() => api("/api/notifications").then(setRows).catch(e => setErr(e.message)), []);
  useEffect(() => { load(); }, [load]);
  const readAll = async () => { await api("/api/notifications/read-all", { method: "POST" }); load(); };
  const read = async (id: string) => { await api(`/api/notifications/${id}/read`, { method: "POST" }); load(); };
  return (
    <>
      <PageTitle title="Notifications" actions={<button className="btn btn-ghost" onClick={readAll}>Mark all as read</button>} />
      <ErrorNote error={err} />
      {rows.length === 0 ? <Empty>You’re all caught up.</Empty> : <ul className="divide-y divide-line">{rows.map(n => (
        <li key={n.id} className={`py-3 flex gap-4 items-start ${n.read ? "opacity-60" : ""}`}>
          <Badge kind={n.level} />
          <div className="flex-1"><div className="font-semibold text-sm">{n.title}</div>{n.message && <p className="text-sm text-mute">{n.message}</p>}
            <div className="text-xs text-mute mt-1">{fmtDate(n.created_at)}{n.analysis_id && <> · <Link className="underline text-teal" to={`/analyses/${n.analysis_id}`}>View analysis</Link></>}</div></div>
          {!n.read && <button className="text-sm underline" onClick={() => read(n.id)}>Mark read</button>}</li>))}</ul>}
    </>
  );
}
