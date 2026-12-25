/** Cyclone replay and the change left under the track. */
import { useEffect, useState } from "react";
import { json, type Impact, type Storm, type StormDetail } from "../api";

interface Props {
  source: string;
  onStorm: (storm: StormDetail | null) => void;
  onDate: (date: string) => void;
  onImpact: (label: string, values: (number | null)[]) => void;
}

const MAPS: Record<string, string> = {
  sst_change: "Surface temperature change",
  subsurface_change_100m: "Change at 100 m",
  tchp_change: "Heat potential change",
  tchp_before: "Heat potential before",
  d26_change: "Change of the 26° depth",
  ohc300_change: "Heat content change",
};

export default function Cyclones({ source, onStorm, onDate, onImpact }: Props) {
  const [storms, setStorms] = useState<Storm[]>([]);
  const [chosen, setChosen] = useState<StormDetail | null>(null);
  const [impact, setImpact] = useState<Impact | null>(null);
  const [frame, setFrame] = useState<number | null>(null);
  const [message, setMessage] = useState("");

  useEffect(() => {
    json<Storm[]>("/api/cyclones", { first: 2010 })
      .then(setStorms)
      .catch((e: Error) => setMessage(e.message));
  }, []);

  useEffect(() => {
    if (frame === null || !chosen) return;
    onDate(chosen.frames[frame].date);
    const timer = window.setTimeout(() => setFrame(frame + 1 < chosen.frames.length ? frame + 1 : null), 1200);
    return () => window.clearTimeout(timer);
  }, [frame, chosen]);

  const choose = (sid: string) => {
    setImpact(null);
    setFrame(null);
    if (!sid) {
      setChosen(null);
      onStorm(null);
      return;
    }
    json<StormDetail>(`/api/cyclones/${sid}`)
      .then((storm) => {
        setChosen(storm);
        onStorm(storm);
        onDate(storm.track[0].time.slice(0, 10));
      })
      .catch((e: Error) => setMessage(e.message));
  };

  const measure = () => {
    if (!chosen) return;
    setMessage("Comparing the weeks before and after…");
    json<Impact>(`/api/cyclones/${chosen.sid}/impact`, { source })
      .then((found) => {
        setImpact(found);
        setMessage("");
        onImpact(MAPS.sst_change, found.maps.sst_change);
      })
      .catch((e: Error) => setMessage(e.message));
  };

  return (
    <section className="panel">
      <h3>Cyclones</h3>
      <select value={chosen?.sid ?? ""} onChange={(e) => choose(e.target.value)}>
        <option value="">— choose a storm —</option>
        {[...storms].reverse().map((s) => (
          <option key={s.sid} value={s.sid}>
            {s.start.slice(0, 4)} {s.name} ({s.class})
          </option>
        ))}
      </select>
      {chosen && (
        <div className="row">
          <button onClick={() => setFrame(frame === null ? 0 : null)}>{frame === null ? "Replay" : "Stop"}</button>
          <button onClick={measure}>Change under the track</button>
        </div>
      )}
      {frame !== null && chosen && (
        <p>
          {chosen.frames[frame].date}: {chosen.frames[frame].position?.class ?? "no storm that day"}
        </p>
      )}
      {impact && (
        <>
          <p>
            Mean surface change {impact.summary.mean_sst_change?.toFixed(2)} °C, strongest cooling {impact.summary.strongest_cooling?.toFixed(2)} °C, heat potential before{" "}
            {impact.summary.mean_tchp_before?.toFixed(0)} kJ/cm².
          </p>
          <div className="row">
            {Object.entries(MAPS).map(([key, label]) => (
              <button key={key} onClick={() => onImpact(label, impact.maps[key])}>
                {label}
              </button>
            ))}
          </div>
        </>
      )}
      {message && <p className="muted">{message}</p>}
    </section>
  );
}
