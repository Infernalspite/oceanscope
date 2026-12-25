/** OceanScope viewer: a 3D temperature block and a map of one day, with profiles and sections. */
import { useEffect, useMemo, useState } from "react";
import {
  addDays,
  field as loadField,
  json,
  level,
  type Column,
  type Field,
  type Meta,
  type Observation,
  type Profile,
  type Section,
} from "./api";
import { autoRange, defaultPalette, type Scale } from "./color";
import Block3D, { type Cut } from "./components/Block3D";
import ColorBar from "./components/ColorBar";
import MapView from "./components/MapView";
import { ColumnPanel, ProfilePanel, SectionPanel } from "./components/Panels";

type View = "block" | "map";

/** Load something whenever its key changes; stale answers are dropped. */
function useLoaded<T>(key: string | null, load: (signal: AbortSignal) => Promise<T>): { value: T | null; error: string | null } {
  const [state, setState] = useState<{ value: T | null; error: string | null }>({ value: null, error: null });
  useEffect(() => {
    if (!key) {
      setState({ value: null, error: null });
      return;
    }
    const controller = new AbortController();
    load(controller.signal)
      .then((value) => setState({ value, error: null }))
      .catch((error: Error) => {
        if (error.name !== "AbortError") setState({ value: null, error: error.message });
      });
    return () => controller.abort();
  }, [key]);
  return state;
}

export default function App() {
  const meta = useLoaded<Meta>("meta", (signal) => json<Meta>("/api/meta", {}, signal));
  if (meta.error) return <p className="message">The service is not answering: {meta.error}</p>;
  if (!meta.value) return <p className="message">Loading…</p>;
  if (!meta.value.layers.length) return <p className="message">No processed data yet. Run the download and processing scripts.</p>;
  return <Viewer meta={meta.value} />;
}

function Viewer({ meta }: { meta: Meta }) {
  const variables = useMemo(() => [...new Set(meta.layers.map((l) => l.variable))], [meta]);
  const [variable, setVariable] = useState(variables.includes("temperature") ? "temperature" : variables[0]);
  const sources = meta.layers.filter((l) => l.variable === variable);
  const [chosen, setSource] = useState(sources[0]?.source ?? "");
  const layer = sources.find((l) => l.source === chosen) ?? sources[0];
  const [minus, setMinus] = useState("");
  const [date, setDate] = useState(layer.last);
  const [depthIndex, setDepthIndex] = useState(0);
  const [view, setView] = useState<View>("block");
  const [exaggeration, setExaggeration] = useState(1);
  const [linearDepth, setLinearDepth] = useState(false);
  const [showLayers, setShowLayers] = useState(false);
  const [opacity, setOpacity] = useState(1);
  const [isothermOn, setIsothermOn] = useState(false);
  const [isotherm, setIsotherm] = useState(26);
  const [showCurrents, setShowCurrents] = useState(false);
  const [showArgo, setShowArgo] = useState(true);
  const [showOthers, setShowOthers] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [sectionMode, setSectionMode] = useState(false);
  const [ends, setEnds] = useState<[[number, number], [number, number]] | null>(null);
  const [point, setPoint] = useState<{ lat: number; lon: number } | null>(null);
  const [picked, setPicked] = useState<Observation | null>(null);
  const [custom, setCustom] = useState<Scale | null>(null);
  const [cut, setCut] = useState<Cut>({ latLow: 0, latHigh: meta.lat.length - 1, lonLow: 0, lonHigh: meta.lon.length - 1 });

  // keep the date inside what the chosen layer has
  useEffect(() => {
    if (date < layer.first) setDate(layer.first);
    else if (date > layer.last) setDate(layer.last);
  }, [layer.first, layer.last]);

  useEffect(() => setCustom(null), [variable, minus]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => setDate((d) => (d >= layer.last ? layer.first : addDays(d, 1))), 900);
    return () => window.clearInterval(timer);
  }, [playing, layer.first, layer.last]);

  const params = { variable, source: layer.source, date, minus: minus || undefined };
  const main = useLoaded<Field>(`field:${variable}:${layer.source}:${date}:${minus}`, (signal) => loadField("/api/field", params, signal));

  const depth = meta.depths[depthIndex];
  const currents = useLoaded<{ u: Float32Array; v: Float32Array }>(showCurrents ? `currents:${date}:${depth}` : null, async (signal) => {
    const source = meta.layers.some((l) => l.variable === "u" && l.source === "glorys") ? "glorys" : "oscar";
    const [u, v] = await Promise.all(
      ["u", "v"].map((name) => loadField("/api/field", { variable: name, source, date, depth: source === "glorys" ? depth : undefined }, signal)),
    );
    return { u: u.data, v: v.data };
  });

  const kinds = [showArgo ? "argo" : "", showOthers ? "ctd,glider,mooring" : ""].filter(Boolean).join(",");
  const observations = useLoaded<Observation[]>(kinds ? `obs:${date}:${kinds}` : null, (signal) =>
    json<Observation[]>("/api/observations", { date, days: 3, kinds }, signal),
  );

  const column = useLoaded<Column>(point ? `point:${point.lat}:${point.lon}:${date}:${variable}` : null, (signal) =>
    json<Column>("/api/point", { ...point!, date, variable: variable === "anomaly" ? "temperature" : variable }, signal),
  );

  const profile = useLoaded<Profile>(picked ? `profile:${picked.table}:${picked.platform}:${picked.cycle}` : null, (signal) =>
    json<Profile>(`/api/observations/${picked!.table}/${picked!.platform}/${picked!.cycle}`, {}, signal),
  );

  const section = useLoaded<Section>(ends && layer.depth ? `section:${JSON.stringify(ends)}:${date}:${variable}:${layer.source}` : null, (signal) =>
    json<Section>(
      "/api/section",
      { lat0: ends![0][1], lon0: ends![0][0], lat1: ends![1][1], lon1: ends![1][0], date, variable, source: layer.source },
      signal,
    ),
  );

  const symmetric = variable === "anomaly" || minus !== "" || variable === "sea_level" || variable === "u" || variable === "v" || variable.startsWith("wind");
  const scale: Scale = useMemo(() => {
    if (custom) return custom;
    const log = variable.startsWith("chlorophyll");
    const [min, max] = main.value ? autoRange(main.value.data, symmetric, log) : [0, 1];
    return { palette: defaultPalette(variable, minus !== ""), min, max, log };
  }, [custom, main.value, variable, minus]);

  const path = useMemo(() => {
    if (!ends) return null;
    return Array.from({ length: 80 }, (_, k) => ({
      lon: ends[0][0] + ((ends[1][0] - ends[0][0]) * k) / 79,
      lat: ends[0][1] + ((ends[1][1] - ends[0][1]) * k) / 79,
    }));
  }, [ends]);

  const slider = (label: string, value: number, low: number, high: number, set: (v: number) => void, text: string) => (
    <label>
      {label}: {text}
      <input type="range" min={low} max={high} value={value} onChange={(e) => set(Number(e.target.value))} />
    </label>
  );

  return (
    <div className="app">
      <header className="top">
        <h1>OceanScope</h1>
        <div className="row">
          {(["block", "map"] as View[]).map((name) => (
            <button key={name} className={view === name ? "active" : ""} onClick={() => setView(name)}>
              {name === "block" ? "3D block" : "Map"}
            </button>
          ))}
        </div>
        <div className="row">
          <button onClick={() => setDate(addDays(date, -1))} aria-label="Previous day">
            ◀
          </button>
          <input type="date" value={date} min={layer.first} max={layer.last} onChange={(e) => e.target.value && setDate(e.target.value)} />
          <button onClick={() => setDate(addDays(date, 1))} aria-label="Next day">
            ▶
          </button>
          <button className={playing ? "active" : ""} onClick={() => setPlaying(!playing)}>
            {playing ? "Stop" : "Animate"}
          </button>
        </div>
        <span className="notice">{meta.notice}</span>
      </header>

      <aside className="controls">
        <label>
          Parameter
          <select value={variable} onChange={(e) => setVariable(e.target.value)}>
            {variables.map((name) => (
              <option key={name} value={name}>
                {name.replace(/_/g, " ")}
              </option>
            ))}
          </select>
        </label>
        <label>
          Source
          <select value={layer.source} onChange={(e) => setSource(e.target.value)}>
            {sources.map((l) => (
              <option key={l.source} value={l.source}>
                {l.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Show difference from
          <select value={minus} onChange={(e) => setMinus(e.target.value)}>
            <option value="">— nothing —</option>
            {sources
              .filter((l) => l.source !== layer.source)
              .map((l) => (
                <option key={l.source} value={l.source}>
                  {l.label}
                </option>
              ))}
          </select>
        </label>
        {layer.depth && slider("Depth", depthIndex, 0, meta.depths.length - 1, setDepthIndex, `${depth} m`)}

        <fieldset>
          <legend>Cut the block</legend>
          {slider("South edge", cut.latLow, 0, cut.latHigh - 4, (v) => setCut({ ...cut, latLow: v }), `${meta.lat[cut.latLow].toFixed(1)}°N`)}
          {slider("North edge", cut.latHigh, cut.latLow + 4, meta.lat.length - 1, (v) => setCut({ ...cut, latHigh: v }), `${meta.lat[cut.latHigh].toFixed(1)}°N`)}
          {slider("West edge", cut.lonLow, 0, cut.lonHigh - 4, (v) => setCut({ ...cut, lonLow: v }), `${meta.lon[cut.lonLow].toFixed(1)}°E`)}
          {slider("East edge", cut.lonHigh, cut.lonLow + 4, meta.lon.length - 1, (v) => setCut({ ...cut, lonHigh: v }), `${meta.lon[cut.lonHigh].toFixed(1)}°E`)}
        </fieldset>

        {slider("Vertical exaggeration", Math.round(exaggeration * 4), 1, 16, (v) => setExaggeration(v / 4), `${exaggeration}×`)}
        {slider("Opacity", Math.round(opacity * 20), 2, 20, (v) => setOpacity(v / 20), opacity.toFixed(2))}
        <label className="inline">
          <input type="checkbox" checked={linearDepth} onChange={(e) => setLinearDepth(e.target.checked)} /> linear depth axis
        </label>
        <label className="inline">
          <input type="checkbox" checked={showLayers} onChange={(e) => setShowLayers(e.target.checked)} /> show every level
        </label>
        {variable === "temperature" && (
          <label className="inline">
            <input type="checkbox" checked={isothermOn} onChange={(e) => setIsothermOn(e.target.checked)} /> isotherm surface
            <input type="number" value={isotherm} step={1} onChange={(e) => setIsotherm(Number(e.target.value))} />
            °C
          </label>
        )}
        <label className="inline">
          <input type="checkbox" checked={showCurrents} onChange={(e) => setShowCurrents(e.target.checked)} /> currents
        </label>
        <label className="inline">
          <input type="checkbox" checked={showArgo} onChange={(e) => setShowArgo(e.target.checked)} /> Argo floats
        </label>
        <label className="inline">
          <input type="checkbox" checked={showOthers} onChange={(e) => setShowOthers(e.target.checked)} /> CTD, gliders, moorings
        </label>
        <button
          className={sectionMode ? "active" : ""}
          onClick={() => {
            setSectionMode(!sectionMode);
            setView("map");
          }}
        >
          {sectionMode ? "Click two points on the map" : "Draw a section"}
        </button>
      </aside>

      <main className="stage">
        {(main.error || profile.error || section.error) && <div className="message">{main.error ?? profile.error ?? section.error}</div>}
        {main.value && view === "block" && layer.depth && (
          <Block3D
            meta={meta}
            field={main.value}
            scale={scale}
            depthIndex={depthIndex}
            cut={cut}
            exaggeration={exaggeration}
            linearDepth={linearDepth}
            showLayers={showLayers}
            opacity={opacity}
            isotherm={isothermOn && variable === "temperature" && !minus ? isotherm : null}
            observations={observations.value ?? []}
            currents={currents.value}
            path={path}
            onPick={setPicked}
            onPoint={(lat, lon) => setPoint({ lat, lon })}
          />
        )}
        {main.value && (view === "map" || !layer.depth) && (
          <MapView
            meta={meta}
            data={level(main.value, depthIndex)}
            scale={scale}
            observations={observations.value ?? []}
            currents={currents.value}
            highlight={null}
            sectionMode={sectionMode}
            section={ends}
            tracks={[]}
            onPick={setPicked}
            onPoint={(lat, lon) => setPoint({ lat, lon })}
            onSection={(next) => {
              setEnds(next);
              setSectionMode(false);
            }}
          />
        )}
      </main>

      <aside className="side">
        {profile.value && <ProfilePanel profile={profile.value} onClose={() => setPicked(null)} />}
        {column.value && <ColumnPanel column={column.value} units={layer.units} onClose={() => setPoint(null)} />}
        {section.value && <SectionPanel section={section.value} palette={scale.palette} units={layer.units} onClose={() => setEnds(null)} />}
        {!profile.value && !column.value && !section.value && <p>Click a float for its profile, or a point for the water column.</p>}
      </aside>

      <footer className="bottom">
        <ColorBar scale={scale} units={layer.units} auto={custom === null} onChange={setCustom} onAuto={() => setCustom(null)} />
      </footer>
    </div>
  );
}
