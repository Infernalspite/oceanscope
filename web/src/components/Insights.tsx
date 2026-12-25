/** Panels about one point or one day: trust, explanation, anomalies, history, next float, embedding. */
import { useMemo } from "react";
import type { Anomalies, AreaSeries, EmbeddingPoint, Explanation, NextFloat, Trust } from "../api";
import Chart from "./Chart";

const depthAxis = { title: { text: "Depth (m)" }, autorange: "reversed" as const };
const fixed = (value: number | null | undefined, digits = 2) => (value === null || value === undefined ? "–" : value.toFixed(digits));

export function TrustPanel({ trust }: { trust: Trust }) {
  const data = useMemo(() => {
    if (!trust.interval) return [];
    const { low, centre, high } = trust.interval;
    return [
      { name: "90% low", x: low, y: trust.depths, mode: "lines" as const, line: { color: "#4a7fb0", width: 1 } },
      { name: "90% high", x: high, y: trust.depths, mode: "lines" as const, fill: "tonextx" as const, line: { color: "#4a7fb0", width: 1 } },
      { name: "estimate", x: centre, y: trust.depths, mode: "lines+markers" as const, line: { color: "#ffb000" } },
    ];
  }, [trust]);
  const near = trust.nearest_float;
  return (
    <section className="panel">
      <h3>Can this be trusted?</h3>
      <p>
        {near ? `Nearest float: ${near.km.toFixed(0)} km away, ${near.age_days} day(s) old.` : "No float nearby in the last 10 days."}
        {trust.observed_share !== null && ` Surface inputs observed: ${(100 * trust.observed_share).toFixed(0)}%.`}
      </p>
      {trust.interval ? (
        <Chart data={data} layout={{ xaxis: { title: { text: "°C" } }, yaxis: depthAxis }} height={300} />
      ) : (
        <p className="muted">No calibrated interval for this day.</p>
      )}
      {trust.skill && (
        <table>
          <thead>
            <tr>
              <th>Depth</th>
              <th>Error °C</th>
              <th>Skill</th>
            </tr>
          </thead>
          <tbody>
            {trust.depths.map((z, k) => (
              <tr key={z}>
                <td>{z} m</td>
                <td>{fixed(trust.skill!.rmse[k])}</td>
                <td>{fixed(trust.skill!.skill[k])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {trust.skill && <p className="muted">Against 2021 floats in the {trust.skill.region.replace(/_/g, " ")}. Skill 1 is perfect, 0 no better than the usual value.</p>}
    </section>
  );
}

export function ExplainPanel({ explanation }: { explanation: Explanation }) {
  const data = useMemo(() => {
    const names = Object.keys(explanation.shap)
      .filter((n) => explanation.shap[n] !== 0 || explanation.integrated_gradients[n] !== 0)
      .sort((a, b) => Math.abs(explanation.shap[a]) - Math.abs(explanation.shap[b]));
    return [
      { name: "SHAP", type: "bar" as const, orientation: "h" as const, y: names, x: names.map((n) => explanation.shap[n]) },
      { name: "Integrated gradients", type: "bar" as const, orientation: "h" as const, y: names, x: names.map((n) => explanation.integrated_gradients[n]) },
    ];
  }, [explanation]);
  return (
    <section className="panel">
      <h3>
        Why {explanation.anomaly >= 0 ? "+" : ""}
        {explanation.anomaly.toFixed(2)} °C from normal at {explanation.depth} m?
      </h3>
      <p className="muted">Each bar is what one input added or took away, by two independent methods.</p>
      <Chart data={data} layout={{ barmode: "group", margin: { l: 90, r: 8, t: 8, b: 30 } }} height={320} />
    </section>
  );
}

export function AnomalyPanel({ summary }: { summary: Anomalies }) {
  const percent = (cells: number) => `${((100 * cells) / summary.sea_cells).toFixed(1)}%`;
  return (
    <section className="panel">
      <h3>Unusual on {summary.date}</h3>
      <p className="muted">
        Detector: {summary.detector}. {summary.uncertainty_checked ? "Flags within the uncertainty are not counted as events." : "No calibrated uncertainty to check against."}
      </p>
      <table>
        <tbody>
          {Object.entries(summary.status).map(([name, cells]) => (
            <tr key={name}>
              <td>{name}</td>
              <td>{percent(cells)}</td>
            </tr>
          ))}
          <tr>
            <td>subsurface warming</td>
            <td>{percent(summary.subsurface_warming_cells)}</td>
          </tr>
          <tr>
            <td>thermocline shallower / deeper</td>
            <td>
              {percent(summary.thermocline_shallower_cells)} / {percent(summary.thermocline_deeper_cells)}
            </td>
          </tr>
          <tr>
            <td>unusual gradients / new inversions</td>
            <td>
              {percent(summary.unusual_gradient_cells)} / {percent(summary.new_inversion_cells)}
            </td>
          </tr>
          <tr>
            <td>records high / low</td>
            <td>
              {percent(summary.record_high_cells)} / {percent(summary.record_low_cells)}
            </td>
          </tr>
        </tbody>
      </table>
      <h4>Marine heatwaves (share of sea)</h4>
      <table>
        <tbody>
          {Object.entries(summary.heatwave).map(([depth, counts]) => (
            <tr key={depth}>
              <td>{depth}</td>
              {Object.entries(counts).map(([name, cells]) => (
                <td key={name} title={name}>
                  {name.slice(0, 3)} {percent(cells)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

export function SeriesPanel({ series, label }: { series: AreaSeries; label: string }) {
  const data = useMemo(
    () => [
      { name: "this period", x: series.dates, y: series.values, mode: "lines" as const, line: { color: "#ffb000" } },
      { name: "normal", x: series.dates, y: series.normal, mode: "lines" as const, line: { color: "#9aa5b1", dash: "dash" as const } },
    ],
    [series],
  );
  return (
    <section className="panel">
      <h3>{label}</h3>
      <Chart data={data} height={240} />
    </section>
  );
}

export function NextFloatPanel({ result, onGo }: { result: NextFloat; onGo: (lat: number, lon: number) => void }) {
  return (
    <section className="panel">
      <h3>Where should the next float go?</h3>
      <p className="muted">Ranked by how much uncertainty one more profile would remove. Based on the {result.basis}.</p>
      <ol>
        {result.best.slice(0, 5).map((p) => (
          <li key={`${p.lat}:${p.lon}`}>
            <button onClick={() => onGo(p.lat, p.lon)}>
              {p.lat.toFixed(1)}°N {p.lon.toFixed(1)}°E
            </button>{" "}
            spread {p.uncertainty.toFixed(2)} °C
          </li>
        ))}
      </ol>
    </section>
  );
}

export function EmbeddingPanel({ points }: { points: EmbeddingPoint[] }) {
  const data = useMemo(() => {
    const seasons = [...new Set(points.map((p) => p.season))];
    return seasons.map((season) => {
      const chosen = points.filter((p) => p.season === season);
      return {
        name: season.replace(/_/g, " "),
        type: "scatter" as const,
        mode: "markers" as const,
        x: chosen.map((p) => p.x),
        y: chosen.map((p) => p.y),
        text: chosen.map((p) => `${p.day} · ${p.iod}`),
        marker: { size: 5 },
      };
    });
  }, [points]);
  if (!points.length) return <p className="muted">The embedding has not been computed yet (scripts/explain.py).</p>;
  return (
    <section className="panel">
      <h3>What the model learnt about the surface</h3>
      <p className="muted">Each dot is one day, placed by the model's internal summary of the satellite data.</p>
      <Chart data={data} height={300} />
    </section>
  );
}
