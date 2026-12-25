/** Colour-bar editor: palette, range, linear or logarithmic. */
import { CATEGORIES, gradient, paletteColour, PALETTES, type Scale } from "../color";

interface Props {
  variable: string;
  scale: Scale;
  units: string;
  auto: boolean;
  onChange: (scale: Scale) => void;
  onAuto: () => void;
}

export default function ColorBar({ variable, scale, units, auto, onChange, onAuto }: Props) {
  const names = CATEGORIES[variable];
  if (names) {
    return (
      <div className="row legend">
        {names.map((name, code) => (
          <span key={name}>
            <i style={{ background: `rgb(${paletteColour(scale.palette, code / (names.length - 1)).join(",")})` }} /> {name}
          </span>
        ))}
      </div>
    );
  }
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) =>
    scale.log && scale.min > 0 ? scale.min * Math.pow(scale.max / scale.min, t) : scale.min + t * (scale.max - scale.min),
  );
  return (
    <div className="colorbar">
      <div className="strip" style={{ background: gradient(scale.palette) }} />
      <div className="ticks">
        {ticks.map((t, k) => (
          <span key={k}>{Math.abs(t) >= 100 ? t.toFixed(0) : t.toFixed(Math.abs(t) < 1 ? 2 : 1)}</span>
        ))}
      </div>
      <div className="row">
        <span>{units}</span>
        <select value={scale.palette} onChange={(e) => onChange({ ...scale, palette: e.target.value })} aria-label="Palette">
          {Object.keys(PALETTES).map((name) => (
            <option key={name}>{name}</option>
          ))}
        </select>
        <input type="number" step="any" value={Number(scale.min.toFixed(3))} aria-label="Colour minimum" onChange={(e) => onChange({ ...scale, min: Number(e.target.value) })} />
        <input type="number" step="any" value={Number(scale.max.toFixed(3))} aria-label="Colour maximum" onChange={(e) => onChange({ ...scale, max: Number(e.target.value) })} />
        <label>
          <input type="checkbox" checked={scale.log} onChange={(e) => onChange({ ...scale, log: e.target.checked })} /> log
        </label>
        <button onClick={onAuto} disabled={auto}>
          auto
        </button>
      </div>
    </div>
  );
}
