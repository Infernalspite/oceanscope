/** OceanScope viewer: globe, 3D block and map of one day, with profiles, trust, events, history and data. */
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  addDays,
  field as loadField,
  json,
  level,
  toField,
  type Anomalies,
  type AreaSeries,
  type Column,
  type EmbeddingPoint,
  type Explanation,
  type Field,
  type Meta,
  type NextFloat,
  type Observation,
  type Profile,
  type Section,
  type StormDetail,
  type TourStep,
  type Trust,
  type Upload,
  type UploadedProfile,
  type View,
} from "./api";
import { autoRange, defaultPalette, type Scale } from "./color";
import Block3D, { type Cut } from "./components/Block3D";
import ColorBar from "./components/ColorBar";
import Cyclones from "./components/Cyclones";
import Assistant from "./components/Assistant";
import DataPanel from "./components/DataPanel";
import Globe, { type Marker, type Track } from "./components/Globe";
import { AnomalyPanel, EmbeddingPanel, ExplainPanel, NextFloatPanel, SeriesPanel, TrustPanel } from "./components/Insights";
import MapView from "./components/MapView";
import { ColumnPanel, ProfilePanel, SectionPanel } from "./components/Panels";
import Tours from "./components/Tour";

type Tab = "point" | "events" | "history" | "data" | "ask";
const TABS: Record<Tab, string> = { point: "Point", events: "Events", history: "History", data: "Data", ask: "Ask" };
const KINDS = { argo: "Argo floats", ctd: "CTD and XBT", glider: "Gliders", mooring: "Moorings", bgc: "BGC floats" };
const QUANTITIES: Record<string, string> = {
  temperature: "Temperature at depth",
  d20: "Depth of 20 °C",
  d26: "Depth of 26 °C",
  tchp: "Cyclone heat potential",
  ohc300: "Heat content 0-300 m",
  ild: "Isothermal layer depth",
};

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
  const [volume, setVolume] = useState(false);
  const [range, setRange] = useState<[number, number]>([0, 1]);
  const [isothermOn, setIsothermOn] = useState(false);
  const [isotherm, setIsotherm] = useState(26);
  const [showCurrents, setShowCurrents] = useState(false);
  const [kinds, setKinds] = useState<string[]>(["argo"]);
  const [showEvents, setShowEvents] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [step, setStep] = useState(1);
  const [sectionMode, setSectionMode] = useState(false);
  const [ends, setEnds] = useState<[[number, number], [number, number]] | null>(null);
  const [point, setPoint] = useState<{ lat: number; lon: number } | null>(null);
  const [picked, setPicked] = useState<Observation | null>(null);
  const [custom, setCustom] = useState<Scale | null>(null);
  const [cut, setCut] = useState<Cut>({ latLow: 0, latHigh: meta.lat.length - 1, lonLow: 0, lonHigh: meta.lon.length - 1 });
  const [tab, setTab] = useState<Tab>("point");
  const [overlay, setOverlay] = useState<{ label: string; field: Field } | null>(null);
  const [uploaded, setUploaded] = useState<Observation[]>([]);
  const [storm, setStorm] = useState<StormDetail | null>(null);
  const [floatsWanted, setFloatsWanted] = useState(false);
  const [explainAt, setExplainAt] = useState<string | null>(null);
  const [region, setRegion] = useState("north_indian");
  const [quantity, setQuantity] = useState("temperature");
  const [outreach, setOutreach] = useState(false);
  const [camera, setCamera] = useState<[number, number, number] | null>(null);

  const has = (name: string, source: string) => meta.layers.some((l) => l.variable === name && l.source === source);
  const modelled = has("temperature", "aquadepth");
  const analysed = has("events", "aquadepth") ? "aquadepth" : has("events", "glorys") ? "glorys" : null;
  const depth = meta.depths[depthIndex];

  // keep the date inside what the chosen layer has
  useEffect(() => {
    if (date < layer.first) setDate(layer.first);
    else if (date > layer.last) setDate(layer.last);
  }, [date, layer.first, layer.last]);

  useEffect(() => setCustom(null), [variable, minus]);
  useEffect(() => setOverlay(null), [variable, chosen]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => setDate((d) => (addDays(d, step) > layer.last ? layer.first : addDays(d, step))), 900);
    return () => window.clearInterval(timer);
  }, [playing, step, layer.first, layer.last]);

  const params = { variable, source: layer.source, date, minus: minus || undefined };
  const main = useLoaded<Field>(`field:${variable}:${layer.source}:${date}:${minus}`, (signal) => loadField("/api/field", params, signal));

  const currents = useLoaded<{ u: Float32Array; v: Float32Array }>(showCurrents ? `currents:${date}:${depth}` : null, async (signal) => {
    const source = has("u", "glorys") ? "glorys" : "oscar";
    const [u, v] = await Promise.all(
      ["u", "v"].map((name) => loadField("/api/field", { variable: name, source, date, depth: source === "glorys" ? depth : undefined }, signal)),
    );
    return { u: u.data, v: v.data };
  });

  const events = useLoaded<Field>(showEvents && analysed ? `events:${analysed}:${date}` : null, (signal) =>
    loadField("/api/field", { variable: "events", source: analysed!, date }, signal),
  );
  const highlight = useMemo(() => (events.value ? Uint8Array.from(events.value.data, (v) => (v === 1 ? 1 : 0)) : null), [events.value]);

  const wanted = kinds.join(",");
  const observations = useLoaded<Observation[]>(wanted ? `obs:${date}:${wanted}` : null, (signal) =>
    json<Observation[]>("/api/observations", { date, days: 3, kinds: wanted }, signal),
  );
  const markersObserved = useMemo(() => [...(observations.value ?? []), ...uploaded], [observations.value, uploaded]);

  const column = useLoaded<Column>(point ? `point:${point.lat}:${point.lon}:${date}:${variable}` : null, (signal) =>
    json<Column>("/api/point", { ...point!, date, variable: variable === "salinity" ? "salinity" : "temperature" }, signal),
  );
  const trust = useLoaded<Trust>(point && modelled ? `trust:${point.lat}:${point.lon}:${date}` : null, (signal) =>
    json<Trust>("/api/trust", { ...point!, date }, signal),
  );
  const explanation = useLoaded<Explanation>(explainAt, (signal) => {
    const [lat, lon, day, z] = explainAt!.split("|");
    return json<Explanation>("/api/explain", { lat, lon, date: day, depth: z }, signal);
  });

  const profile = useLoaded<Profile>(picked && picked.table !== "upload" ? `profile:${picked.table}:${picked.platform}:${picked.cycle}` : null, (signal) =>
    json<Profile>(`/api/observations/${picked!.table}/${picked!.platform}/${picked!.cycle}`, {}, signal),
  );

  const section = useLoaded<Section>(ends && layer.depth ? `section:${JSON.stringify(ends)}:${date}:${variable}:${layer.source}` : null, (signal) =>
    json<Section>("/api/section", { lat0: ends![0][1], lon0: ends![0][0], lat1: ends![1][1], lon1: ends![1][0], date, variable, source: layer.source }, signal),
  );

  const anomalies = useLoaded<Anomalies>(tab === "events" && analysed ? `anomalies:${analysed}:${date}` : null, (signal) =>
    json<Anomalies>("/api/anomalies", { date, source: analysed! }, signal),
  );
  const nextFloat = useLoaded<NextFloat>(floatsWanted ? `nextfloat:${date}` : null, (signal) => json<NextFloat>("/api/nextfloat", { date }, signal));

  const seriesKey = tab === "history" ? `series:${region}:${quantity}:${depth}:${date}:${layer.source}` : null;
  const series = useLoaded<AreaSeries>(seriesKey, (signal) => {
    const source = has("temperature", layer.source) ? layer.source : "glorys";
    return json<AreaSeries>(
      "/api/series",
      { region, name: quantity, source, depth: quantity === "temperature" ? depth : 0, start: addDays(date, -360), end: date, step: 5 },
      signal,
    );
  });
  const embedding = useLoaded<EmbeddingPoint[]>(tab === "history" ? "embedding" : null, (signal) => json<EmbeddingPoint[]>("/api/embedding", {}, signal));

  const symmetric = variable === "anomaly" || minus !== "" || variable === "sea_level" || variable === "u" || variable === "v" || variable.startsWith("wind");
  const scale: Scale = useMemo(() => {
    if (custom) return custom;
    if (variable === "events") return { palette: "status", min: 0, max: 3, log: false };
    if (variable === "heatwave") return { palette: "heat", min: 0, max: 4, log: false };
    const log = variable.startsWith("chlorophyll");
    const [min, max] = main.value ? autoRange(main.value.data, symmetric, log) : [0, 1];
    return { palette: defaultPalette(variable, minus !== ""), min, max, log };
  }, [custom, main.value, variable, minus]);

  const overlayScale: Scale | null = useMemo(() => {
    if (!overlay) return null;
    const signed = overlay.field.min < 0 && overlay.field.max > 0;
    const [min, max] = autoRange(overlay.field.data, signed, false);
    return { palette: signed ? "balance" : "viridis", min, max, log: false };
  }, [overlay]);

  const path = useMemo(() => {
    if (!ends) return null;
    return Array.from({ length: 80 }, (_, k) => ({
      lon: ends[0][0] + ((ends[1][0] - ends[0][0]) * k) / 79,
      lat: ends[0][1] + ((ends[1][1] - ends[0][1]) * k) / 79,
    }));
  }, [ends]);

  const tracks: Track[] = useMemo(
    () => (storm ? [{ name: storm.name, path: storm.track.map((p) => [p.lon, p.lat] as [number, number]) }] : []),
    [storm],
  );
  const markers: Marker[] = useMemo(() => {
    const out: Marker[] = (nextFloat.value?.best.slice(0, 5) ?? []).map((p, k) => ({ lat: p.lat, lon: p.lon, label: String(k + 1) }));
    const today = storm?.frames.find((f) => f.date === date)?.position;
    if (today) out.push({ lat: today.lat, lon: today.lon, label: storm!.name });
    return out;
  }, [nextFloat.value, storm, date]);

  const shownData = overlay ? overlay.field.data : main.value ? level(main.value, depthIndex) : null;
  const shownScale = overlayScale ?? scale;

  const showUpload = useCallback(
    (upload: Upload, name: string) => {
      setView((v) => (v === "block" ? "map" : v));
      if (upload.kind === "grid") {
        loadField(`/api/uploads/${upload.id}/field`, { variable: name, depth: depthIndex })
          .then((found) => setOverlay({ label: `${upload.name}: ${name}`, field: found }))
          .catch(() => setOverlay(null));
      } else {
        json<UploadedProfile[]>(`/api/uploads/${upload.id}/profiles`).then((found) =>
          setUploaded(
            found.map((p, k) => ({ kind: "upload", table: "upload", platform: p.platform, cycle: k, time: p.time ?? "", lat: p.lat, lon: p.lon, max_depth: 0 })),
          ),
        );
      }
    },
    [depthIndex],
  );

  const applyStep = useCallback(
    (tourStep: TourStep) => {
      if (tourStep.view) setView(tourStep.view);
      if (tourStep.variable && variables.includes(tourStep.variable)) setVariable(tourStep.variable);
      if (tourStep.source) setSource(tourStep.source);
      if (tourStep.date) setDate(tourStep.date);
      if (tourStep.depth !== undefined) setDepthIndex(Math.max(0, meta.depths.indexOf(tourStep.depth)));
      if (tourStep.camera) setCamera([...tourStep.camera]);
      if (tourStep.argo) setKinds((k) => (k.includes("argo") ? k : [...k, "argo"]));
      setMinus("");
      setOverlay(null);
    },
    [variables, meta],
  );

  const onPoint = useCallback((lat: number, lon: number) => {
    setPoint({ lat, lon });
    setExplainAt(null);
    setTab("point");
  }, []);
  const onPick = useCallback((o: Observation) => {
    setPicked(o);
    setTab("point");
  }, []);

  const slider = (label: string, value: number, low: number, high: number, set: (v: number) => void, text: string) => (
    <label>
      {label}: {text}
      <input type="range" min={low} max={high} value={value} onChange={(e) => set(Number(e.target.value))} />
    </label>
  );
  const check = (label: string, on: boolean, set: (v: boolean) => void) => (
    <label className="inline">
      <input type="checkbox" checked={on} onChange={(e) => set(e.target.checked)} /> {label}
    </label>
  );
  const errors = main.error ?? profile.error ?? section.error ?? currents.error ?? nextFloat.error;

  return (
    <div className={outreach ? "app outreach" : "app"}>
      <header className="top">
        <h1>OceanScope</h1>
        <div className="row">
          {(["globe", "block", "map"] as View[]).map((name) => (
            <button key={name} className={view === name ? "active" : ""} onClick={() => setView(name)}>
              {name === "globe" ? "Globe" : name === "block" ? "3D block" : "Map"}
            </button>
          ))}
        </div>
        <div className="row">
          <button onClick={() => setDate(addDays(date, -step))} aria-label="Back in time">
            ◀
          </button>
          <input type="date" value={date} min={layer.first} max={layer.last} onChange={(e) => e.target.value && setDate(e.target.value)} />
          <button onClick={() => setDate(addDays(date, step))} aria-label="Forward in time">
            ▶
          </button>
          <select value={step} onChange={(e) => setStep(Number(e.target.value))} aria-label="Time step">
            <option value={1}>day</option>
            <option value={5}>5 days</option>
            <option value={30}>month</option>
            <option value={365}>year</option>
          </select>
          <button className={playing ? "active" : ""} onClick={() => setPlaying(!playing)}>
            {playing ? "Stop" : "Animate"}
          </button>
        </div>
        <button className={outreach ? "active" : ""} onClick={() => setOutreach(!outreach)}>
          Guided tours
        </button>
        <span className="notice">{meta.notice}</span>
      </header>

      {!outreach && (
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
          {slider("Opacity", Math.round(opacity * 20), 2, 20, (v) => setOpacity(v / 20), opacity.toFixed(2))}

          {view === "block" && (
            <fieldset>
              <legend>3D block</legend>
              {check("volume rendering", volume, setVolume)}
              {volume && slider("Draw from", Math.round(range[0] * 100), 0, 95, (v) => setRange([v / 100, Math.max(range[1], v / 100 + 0.05)]), `${Math.round(range[0] * 100)}%`)}
              {volume && slider("Draw to", Math.round(range[1] * 100), 5, 100, (v) => setRange([Math.min(range[0], v / 100 - 0.05), v / 100]), `${Math.round(range[1] * 100)}%`)}
              {slider("South edge", cut.latLow, 0, cut.latHigh - 4, (v) => setCut({ ...cut, latLow: v }), `${meta.lat[cut.latLow].toFixed(1)}°N`)}
              {slider("North edge", cut.latHigh, cut.latLow + 4, meta.lat.length - 1, (v) => setCut({ ...cut, latHigh: v }), `${meta.lat[cut.latHigh].toFixed(1)}°N`)}
              {slider("West edge", cut.lonLow, 0, cut.lonHigh - 4, (v) => setCut({ ...cut, lonLow: v }), `${meta.lon[cut.lonLow].toFixed(1)}°E`)}
              {slider("East edge", cut.lonHigh, cut.lonLow + 4, meta.lon.length - 1, (v) => setCut({ ...cut, lonHigh: v }), `${meta.lon[cut.lonHigh].toFixed(1)}°E`)}
              {slider("Vertical exaggeration", Math.round(exaggeration * 4), 1, 16, (v) => setExaggeration(v / 4), `${exaggeration}×`)}
              {check("linear depth axis", linearDepth, setLinearDepth)}
              {check("show every level", showLayers, setShowLayers)}
              {variable === "temperature" && (
                <label className="inline">
                  <input type="checkbox" checked={isothermOn} onChange={(e) => setIsothermOn(e.target.checked)} /> isotherm surface
                  <input type="number" value={isotherm} step={1} onChange={(e) => setIsotherm(Number(e.target.value))} />
                  °C
                </label>
              )}
            </fieldset>
          )}

          <fieldset>
            <legend>Overlays</legend>
            {check("currents", showCurrents, setShowCurrents)}
            {analysed && check("mark events", showEvents, setShowEvents)}
            {Object.entries(KINDS).map(([kind, label]) => (
              <label key={kind} className="inline">
                <input type="checkbox" checked={kinds.includes(kind)} onChange={(e) => setKinds(e.target.checked ? [...kinds, kind] : kinds.filter((k) => k !== kind))} />{" "}
                {label}
              </label>
            ))}
          </fieldset>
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
      )}

      <main className="stage">
        {errors && <div className="message">{errors}</div>}
        {overlay && (
          <div className="message overlay">
            {overlay.label} <button onClick={() => setOverlay(null)}>✕</button>
          </div>
        )}
        {main.value && view === "block" && layer.depth && !overlay && (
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
            volume={volume}
            drawRange={range}
            isotherm={isothermOn && variable === "temperature" && !minus ? isotherm : null}
            observations={markersObserved}
            currents={currents.value}
            path={path}
            onPick={onPick}
            onPoint={onPoint}
          />
        )}
        {shownData && (view === "map" || (view === "block" && (!layer.depth || overlay))) && (
          <MapView
            meta={meta}
            data={shownData}
            scale={shownScale}
            opacity={opacity}
            observations={markersObserved}
            currents={currents.value}
            highlight={highlight}
            sectionMode={sectionMode}
            section={ends}
            tracks={tracks}
            markers={markers}
            onPick={onPick}
            onPoint={onPoint}
            onSection={(next) => {
              setEnds(next);
              setSectionMode(false);
              setTab("point");
            }}
          />
        )}
        {shownData && view === "globe" && (
          <Globe
            meta={meta}
            data={shownData}
            scale={shownScale}
            opacity={opacity}
            observations={markersObserved}
            currents={currents.value}
            tracks={tracks}
            markers={markers}
            camera={camera}
            onPick={onPick}
            onPoint={onPoint}
          />
        )}
        {outreach && <Tours onStep={applyStep} onClose={() => setOutreach(false)} />}
      </main>

      {!outreach && (
        <aside className="side">
          <nav className="row tabs">
            {(Object.keys(TABS) as Tab[]).map((name) => (
              <button key={name} className={tab === name ? "active" : ""} onClick={() => setTab(name)}>
                {TABS[name]}
              </button>
            ))}
          </nav>
          {tab === "point" && (
            <>
              {profile.value && <ProfilePanel profile={profile.value} onClose={() => setPicked(null)} />}
              {column.value && <ColumnPanel column={column.value} units={layer.units} onClose={() => setPoint(null)} />}
              {section.value && <SectionPanel section={section.value} palette={scale.palette} units={layer.units} onClose={() => setEnds(null)} />}
              {point && modelled && (
                <button onClick={() => setExplainAt([point.lat, point.lon, date, depth].join("|"))}>Explain the AquaDepth value at {depth} m</button>
              )}
              {explanation.error && <p className="muted">{explanation.error}</p>}
              {explanation.value && <ExplainPanel explanation={explanation.value} />}
              {trust.value && <TrustPanel trust={trust.value} />}
              {!profile.value && !column.value && !section.value && <p>Click a float for its profile, or a point for the water column.</p>}
            </>
          )}
          {tab === "events" && (
            <>
              {!analysed && <p className="muted">The anomaly detectors have not been fitted yet.</p>}
              {anomalies.error && <p className="muted">{anomalies.error}</p>}
              {anomalies.value && <AnomalyPanel summary={anomalies.value} />}
              <div className="row">
                {analysed && <button onClick={() => setVariable("events")}>Map of unusual cells</button>}
                {analysed && <button onClick={() => setVariable("heatwave")}>Map of heatwaves</button>}
                <button className={floatsWanted ? "active" : ""} onClick={() => setFloatsWanted(!floatsWanted)}>
                  Next float
                </button>
              </div>
              {nextFloat.value && (
                <NextFloatPanel
                  result={nextFloat.value}
                  onGo={(lat, lon) => {
                    onPoint(lat, lon);
                    setCamera([lon, lat, 1500]);
                  }}
                />
              )}
              {nextFloat.value && (
                <button onClick={() => setOverlay({ label: "Gain from one more float", field: toField(nextFloat.value!.gain, [meta.lat.length, meta.lon.length]) })}>
                  Show the gain on the map
                </button>
              )}
              <Cyclones
                source={has("temperature", "glorys") ? "glorys" : "aquadepth"}
                onStorm={setStorm}
                onDate={setDate}
                onImpact={(label, values) => {
                  setView((v) => (v === "block" ? "map" : v));
                  setOverlay({ label, field: toField(values, [meta.lat.length, meta.lon.length]) });
                }}
              />
            </>
          )}
          {tab === "history" && (
            <>
              <label>
                Region
                <select value={region} onChange={(e) => setRegion(e.target.value)}>
                  {["north_indian", ...meta.regions.filter((r) => r !== "pacific")].map((r) => (
                    <option key={r} value={r}>
                      {r.replace(/_/g, " ")}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Quantity
                <select value={quantity} onChange={(e) => setQuantity(e.target.value)}>
                  {Object.entries(QUANTITIES).map(([name, label]) => (
                    <option key={name} value={name}>
                      {label}
                    </option>
                  ))}
                </select>
              </label>
              {series.error && <p className="muted">{series.error}</p>}
              {series.value && <SeriesPanel series={series.value} label={`${QUANTITIES[quantity]}: the year to ${date}`} />}
              {embedding.value && <EmbeddingPanel points={embedding.value} />}
            </>
          )}
          {/* kept mounted, so that the conversation survives a look at another tab */}
          <Assistant hidden={tab !== "ask"} date={date} point={point} />
          {tab === "data" && (
            <DataPanel variable={variable} source={layer.source} date={date} depth={layer.depth ? depth : null} onShow={showUpload} />
          )}
        </aside>
      )}

      <footer className="bottom">
        <ColorBar
          variable={overlay ? "" : variable}
          scale={shownScale}
          units={overlay ? "" : layer.units}
          auto={custom === null}
          onChange={setCustom}
          onAuto={() => setCustom(null)}
        />
      </footer>
    </div>
  );
}
