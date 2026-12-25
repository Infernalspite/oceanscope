/** Palettes and the value-to-colour scale shared by the block, the map, the globe and the colour bar. */

export interface Scale {
  palette: string;
  min: number;
  max: number;
  log: boolean;
}

type Stop = [number, number, number];

// control points sampled from the matplotlib and cmocean maps of the same names
export const PALETTES: Record<string, Stop[]> = {
  thermal: [[4, 35, 51], [23, 51, 122], [85, 59, 157], [129, 79, 143], [175, 95, 130], [222, 112, 101], [249, 146, 66], [249, 196, 65], [232, 250, 91]],
  viridis: [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [110, 206, 88], [181, 222, 43], [253, 231, 37]],
  balance: [[24, 28, 67], [39, 82, 169], [69, 138, 188], [155, 188, 201], [241, 236, 235], [214, 162, 142], [191, 87, 64], [142, 28, 43], [60, 9, 18]],
  haline: [[42, 24, 108], [32, 63, 161], [13, 100, 148], [34, 127, 140], [45, 154, 130], [78, 181, 110], [153, 201, 86], [253, 238, 153]],
  algae: [[214, 249, 207], [152, 213, 156], [86, 178, 115], [21, 141, 94], [14, 103, 77], [20, 66, 52], [17, 36, 20]],
  speed: [[255, 253, 205], [215, 207, 107], [141, 174, 48], [53, 141, 32], [11, 103, 50], [23, 66, 47], [23, 35, 19]],
  gray: [[20, 20, 20], [240, 240, 240]],
  status: [[62, 84, 106], [230, 60, 50], [240, 200, 60], [140, 140, 140]],
  heat: [[62, 84, 106], [255, 204, 0], [255, 105, 0], [200, 0, 0], [90, 0, 0]],
};

/** Layers whose values are classes, with the name of each. */
export const CATEGORIES: Record<string, string[]> = {
  events: ["normal", "event", "within the uncertainty", "poorly observed"],
  heatwave: ["none", "moderate", "strong", "severe", "extreme"],
};

/** Red, green, blue of a palette at a position in 0..1. */
export function paletteColour(palette: string, at: number): Stop {
  const stops = PALETTES[palette] ?? PALETTES.viridis;
  const t = Math.min(Math.max(at, 0), 1) * (stops.length - 1);
  const low = Math.min(Math.floor(t), stops.length - 2);
  const weight = t - low;
  return [0, 1, 2].map((k) => Math.round(stops[low][k] * (1 - weight) + stops[low + 1][k] * weight)) as Stop;
}

export function position(value: number, scale: Scale): number {
  if (scale.log && scale.min > 0) {
    return (Math.log(Math.max(value, scale.min)) - Math.log(scale.min)) / (Math.log(scale.max) - Math.log(scale.min) || 1);
  }
  return (value - scale.min) / (scale.max - scale.min || 1);
}

/** Red, green, blue in 0..255. */
export function colour(value: number, scale: Scale): Stop {
  return paletteColour(scale.palette, position(value, scale));
}

export function gradient(palette: string): string {
  const stops = PALETTES[palette] ?? PALETTES.viridis;
  return `linear-gradient(to right, ${stops.map((s) => `rgb(${s.join(",")})`).join(", ")})`;
}

export function defaultPalette(variable: string, difference: boolean): string {
  if (variable === "events") return "status";
  if (variable === "heatwave") return "heat";
  if (difference || variable === "anomaly" || variable === "sea_level" || variable.startsWith("wind") || variable === "u" || variable === "v") {
    return "balance";
  }
  if (variable === "salinity" || variable === "sss") return "haline";
  if (variable.startsWith("chlorophyll")) return "algae";
  if (variable === "temperature" || variable === "sst") return "thermal";
  return "viridis";
}

/** A symmetric range for differences and anomalies, otherwise the data range. */
export function autoRange(data: Float32Array, symmetric: boolean, log: boolean): [number, number] {
  const values: number[] = [];
  const step = Math.max(1, Math.floor(data.length / 20000));
  for (let i = 0; i < data.length; i += step) {
    const v = data[i];
    if (Number.isFinite(v) && (!log || v > 0)) values.push(v);
  }
  if (!values.length) return [0, 1];
  values.sort((a, b) => a - b);
  const low = values[Math.floor(0.01 * (values.length - 1))];
  const high = values[Math.floor(0.99 * (values.length - 1))];
  if (symmetric) {
    const limit = Math.max(Math.abs(low), Math.abs(high)) || 1;
    return [-limit, limit];
  }
  return low === high ? [low - 1, high + 1] : [low, high];
}

/** An image of a (lat, lon) field, north at the top; missing cells are transparent. */
export function fieldImage(data: Float32Array, rows: number, columns: number, scale: Scale): HTMLCanvasElement {
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;
  const context = canvas.getContext("2d")!;
  const image = context.createImageData(columns, rows);
  for (let i = 0; i < rows; i++) {
    for (let j = 0; j < columns; j++) {
      const value = data[i * columns + j];
      if (!Number.isFinite(value)) continue;
      const offset = ((rows - 1 - i) * columns + j) * 4;
      const [r, g, b] = colour(value, scale);
      image.data.set([r, g, b, 255], offset);
    }
  }
  context.putImageData(image, 0, 0);
  return canvas;
}
