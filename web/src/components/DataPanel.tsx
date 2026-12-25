/** Bring your own files in, and take data out: downloads, OPeNDAP and OGC addresses. */
import { useEffect, useState } from "react";
import { json, send, url, type Upload } from "../api";

interface Props {
  variable: string;
  source: string;
  date: string;
  depth: number | null;
  onShow: (upload: Upload, variable: string) => void;
}

export default function DataPanel({ variable, source, date, depth, onShow }: Props) {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [message, setMessage] = useState("");
  const [end, setEnd] = useState(date);
  const [everyDepth, setEveryDepth] = useState(false);
  const refresh = () =>
    json<Upload[]>("/api/uploads")
      .then(setUploads)
      .catch((e: Error) => setMessage(e.message));
  useEffect(() => void refresh(), []);
  useEffect(() => setEnd(date), [date]);

  const add = (file: File | undefined) => {
    if (!file) return;
    setMessage(`Reading ${file.name}…`);
    send<Upload>("/api/uploads", { name: file.name }, file)
      .then((made) => {
        setMessage(made.notes.join("; "));
        onShow(made, Object.keys(made.variables)[0]);
        return refresh();
      })
      .catch((e: Error) => setMessage(e.message));
  };

  const dataset = `${variable}_${source}`;
  const origin = window.location.origin;
  const cut = { variable, source, start: date, end, depth: everyDepth ? null : depth };
  return (
    <section className="panel">
      <h3>Your files</h3>
      <input type="file" accept=".nc,.nc4,.cdf,.csv,.txt,.tsv,.dat" onChange={(e) => add(e.target.files?.[0])} />
      <p className="muted">NetCDF grids or delimited text with latitude and longitude columns.</p>
      <ul>
        {uploads.map((u) => (
          <li key={u.id}>
            {u.name}:{" "}
            {Object.keys(u.variables).map((v) => (
              <button key={v} onClick={() => onShow(u, v)}>
                {v}
              </button>
            ))}
          </li>
        ))}
      </ul>
      {message && <p className="muted">{message}</p>}
      <h3>Take the data</h3>
      <label>
        {date} to <input type="date" value={end} min={date} onChange={(e) => setEnd(e.target.value || date)} />
      </label>
      {depth !== null && (
        <label className="inline">
          <input type="checkbox" checked={everyDepth} onChange={(e) => setEveryDepth(e.target.checked)} /> all depth levels (otherwise {depth} m)
        </label>
      )}
      <div className="row">
        <a className="button" href={url("/api/download", { ...cut, format: "netcdf" })}>
          NetCDF (CF)
        </a>
        <a className="button" href={url("/api/download", { ...cut, format: "csv" })}>
          CSV
        </a>
      </div>
      <p className="muted">
        OPeNDAP <code>{`${origin}/dap/${dataset}`}</code>
        <br />
        WMS <code>{`${origin}/wms?service=WMS&request=GetCapabilities`}</code>
        <br />
        WCS <code>{`${origin}/wcs?service=WCS&request=GetCapabilities`}</code>
      </p>
    </section>
  );
}
