/** The right-hand charts: a clicked profile, a clicked column and a drawn section. */
import { useMemo } from "react";
import type { Column, Profile, Section } from "../api";
import { PALETTES } from "../color";
import Chart from "./Chart";

const NAMES: Record<string, string> = {
  aquadepth: "AquaDepth",
  glorys: "GLORYS12",
  armor3d: "ARMOR3D",
  climatology: "Climatology",
};
const COLOURS: Record<string, string> = {
  observed: "#ffffff",
  aquadepth: "#ffb000",
  glorys: "#4cc3ff",
  armor3d: "#8ee26b",
  climatology: "#9aa5b1",
};

const depthAxis = { title: { text: "Depth (m)" }, autorange: "reversed" as const };

function line(name: string, x: (number | null)[], depths: number[]) {
  return {
    name: NAMES[name] ?? name,
    x,
    y: depths,
    mode: "lines+markers" as const,
    line: { color: COLOURS[name] ?? "#cccccc", width: name === "observed" ? 3 : 1.5 },
    marker: { size: name === "observed" ? 6 : 4 },
  };
}

export function ProfilePanel({ profile, onClose }: { profile: Profile; onClose: () => void }) {
  const data = useMemo(
    () => [
      line("observed", profile.temperature, profile.depths),
      ...Object.entries(profile.compare).map(([name, values]) => line(name, values, profile.depths)),
    ],
    [profile],
  );
  return (
    <section className="panel">
      <header>
        <h3>
          Float {profile.platform}, cycle {profile.cycle}
        </h3>
        <button onClick={onClose}>✕</button>
      </header>
      <p>
        {profile.time.slice(0, 10)} · {profile.lat.toFixed(2)}°N {profile.lon.toFixed(2)}°E
      </p>
      <Chart data={data} layout={{ xaxis: { title: { text: "Temperature (°C)" } }, yaxis: depthAxis }} height={340} />
      {profile.bgc && <BgcChart bgc={profile.bgc} />}
    </section>
  );
}

const BGC = { chl: "Chlorophyll (mg/m³)", o2: "Oxygen (µmol/kg)", no3: "Nitrate (µmol/kg)" };

function BgcChart({ bgc }: { bgc: NonNullable<Profile["bgc"]> }) {
  return (
    <>
      {Object.entries(BGC)
        .filter(([name]) => bgc[name]?.some((v) => v !== null))
        .map(([name, label]) => (
          <Chart
            key={name}
            data={[{ name: label, x: bgc[name], y: bgc.depths, mode: "lines+markers" as const }]}
            layout={{ xaxis: { title: { text: label } }, yaxis: depthAxis }}
            height={220}
          />
        ))}
    </>
  );
}

export function ColumnPanel({ column, units, onClose }: { column: Column; units: string; onClose: () => void }) {
  const data = useMemo(() => Object.entries(column.series).map(([name, values]) => line(name, values, column.depths)), [column]);
  return (
    <section className="panel">
      <header>
        <h3>
          Column at {column.lat.toFixed(2)}°N {column.lon.toFixed(2)}°E
        </h3>
        <button onClick={onClose}>✕</button>
      </header>
      <p>{column.date}</p>
      <Chart data={data} layout={{ xaxis: { title: { text: units } }, yaxis: depthAxis }} height={320} />
    </section>
  );
}

export function SectionPanel({ section, palette, units, onClose }: { section: Section; palette: string; units: string; onClose: () => void }) {
  const data = useMemo(() => {
    const stops = PALETTES[palette] ?? PALETTES.viridis;
    return [
      {
        type: "contour" as const,
        x: section.distance_km,
        y: section.depths,
        z: section.values,
        connectgaps: false,
        ncontours: 24,
        colorscale: stops.map((s, i) => [i / (stops.length - 1), `rgb(${s.join(",")})`] as [number, string]),
        colorbar: { title: { text: units }, thickness: 10 },
      },
    ];
  }, [section, palette, units]);
  return (
    <section className="panel">
      <header>
        <h3>Vertical section</h3>
        <button onClick={onClose}>✕</button>
      </header>
      <Chart data={data} layout={{ xaxis: { title: { text: "Distance (km)" } }, yaxis: { ...depthAxis, type: "linear" } }} height={300} />
    </section>
  );
}
