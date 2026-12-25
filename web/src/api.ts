/** Typed access to the OceanScope service. Fields arrive as raw float32 with their shape in headers. */

export interface Layer {
  variable: string;
  source: string;
  label: string;
  units: string;
  depth: boolean;
  first: string;
  last: string;
}

export interface Meta {
  lat: number[];
  lon: number[];
  depths: number[];
  layers: Layer[];
  regions: string[];
  demonstration: string[];
  notice: string;
}

export interface Field {
  data: Float32Array;
  shape: number[];
  min: number;
  max: number;
}

export interface Observation {
  kind: string;
  table: string;
  platform: string;
  cycle: number;
  time: string;
  lat: number;
  lon: number;
  max_depth: number;
}

export interface Profile {
  platform: string;
  cycle: number;
  time: string;
  lat: number;
  lon: number;
  region: string;
  depths: number[];
  temperature: (number | null)[];
  salinity: (number | null)[];
  compare: Record<string, (number | null)[]>;
  bgc?: ({ depths: number[] } & Record<string, (number | null)[]>) | null;
}

export type View = "globe" | "block" | "map";

export interface TourStep {
  title: string;
  text: string;
  view?: View;
  variable?: string;
  source?: string;
  date?: string;
  depth?: number;
  camera?: [number, number, number];
  argo?: boolean;
}

export interface Tour {
  id: string;
  title: string;
  summary: string;
  steps: TourStep[];
}

export interface Storm {
  sid: string;
  name: string;
  start: string;
  end: string;
  max_wind_kt: number | null;
  class: string;
}

export interface StormDetail {
  sid: string;
  name: string;
  frames: { date: string; position: { lat: number; lon: number; wind_kt: number | null; class: string } | null }[];
  track: { time: string; lat: number; lon: number; wind_kt: number | null }[];
}

export interface Impact {
  sid: string;
  summary: Record<string, number | null>;
  maps: Record<string, (number | null)[]>;
}

export interface Trust {
  date: string;
  depths: number[];
  interval: { centre: (number | null)[]; low: (number | null)[]; high: (number | null)[] } | null;
  nearest_float: { platform: string; km: number; age_days: number } | null;
  observed_share: number | null;
  skill: { region: string; rmse: (number | null)[]; skill: (number | null)[]; floats: number[] } | null;
}

export interface Anomalies {
  date: string;
  source: string;
  detector: string;
  detectors: string[];
  sea_cells: number;
  status: Record<string, number>;
  uncertainty_checked: boolean;
  heatwave: Record<string, Record<string, number>>;
  subsurface_warming_cells: number;
  thermocline_shallower_cells: number;
  thermocline_deeper_cells: number;
  unusual_gradient_cells: number;
  new_inversion_cells: number;
  record_high_cells: number;
  record_low_cells: number;
}

export interface Explanation {
  date: string;
  depth: number;
  anomaly: number;
  integrated_gradients: Record<string, number>;
  shap: Record<string, number>;
  window: number[];
  map: (number | null)[];
}

export interface AreaSeries {
  dates: string[];
  values: (number | null)[];
  normal: (number | null)[];
}

export interface NextFloat {
  date: string;
  basis: string;
  best: { lat: number; lon: number; gain: number; uncertainty: number }[];
  gain: (number | null)[];
}

export interface Upload {
  id: string;
  name: string;
  kind: "grid" | "profiles";
  variables: Record<string, { units: string; depth: boolean }>;
  times?: string[];
  depths?: number[];
  bounds: number[];
  added: string;
  notes: string[];
}

export interface UploadedProfile {
  platform: string;
  time: string | null;
  lat: number;
  lon: number;
  depths: (number | null)[];
  values: Record<string, (number | null)[]>;
}

export interface EmbeddingPoint {
  day: string;
  season: string;
  iod: string;
  x: number;
  y: number;
}

export interface Column {
  lat: number;
  lon: number;
  date: string;
  depths: number[];
  series: Record<string, (number | null)[]>;
}

export interface Section {
  distance_km: number[];
  lat: number[];
  lon: number[];
  depths: number[];
  values: (number | null)[][];
}

export interface Series {
  dates: string[];
  values: (number | null)[];
}

type Params = Record<string, string | number | undefined | null>;

export function url(path: string, params: Params = {}): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") query.set(key, String(value));
  }
  const text = query.toString();
  return text ? `${path}?${text}` : path;
}

async function check(response: Response): Promise<Response> {
  if (!response.ok) {
    let detail = response.statusText;
    try {
      detail = (await response.json()).detail ?? detail;
    } catch {
      // the body was not JSON
    }
    throw new Error(detail);
  }
  return response;
}

export async function json<T>(path: string, params: Params = {}, signal?: AbortSignal): Promise<T> {
  return (await check(await fetch(url(path, params), { signal }))).json() as Promise<T>;
}

/** Send a file as the body of a request. */
export async function send<T>(path: string, params: Params, body: Blob): Promise<T> {
  return (await check(await fetch(url(path, params), { method: "POST", body }))).json() as Promise<T>;
}

export async function post<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return (await check(response)).json() as Promise<T>;
}

/** One turn of the conversation with the ocean assistant. */
export interface Turn {
  role: "user" | "assistant";
  content: string;
}

export interface Answer {
  answer: string;
  used: { tool: string; failed: boolean }[];
  model: string;
  notice: string;
}

/** A field made from a JSON list, with nulls as missing values. */
export function toField(values: (number | null)[], shape: number[]): Field {
  const data = Float32Array.from(values, (v) => (v === null ? NaN : v));
  let min = Infinity;
  let max = -Infinity;
  for (const v of data) {
    if (Number.isFinite(v)) {
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
  }
  return { data, shape, min: Number.isFinite(min) ? min : 0, max: Number.isFinite(max) ? max : 1 };
}

const cache = new Map<string, Field>();

export async function field(path: string, params: Params = {}, signal?: AbortSignal): Promise<Field> {
  const key = url(path, params);
  const known = cache.get(key);
  if (known) return known;
  const response = await check(await fetch(key, { signal }));
  const shape = (response.headers.get("X-Shape") ?? "").split(",").map(Number);
  const result: Field = {
    data: new Float32Array(await response.arrayBuffer()),
    shape,
    min: Number(response.headers.get("X-Min") || "0"),
    max: Number(response.headers.get("X-Max") || "1"),
  };
  cache.set(key, result);
  if (cache.size > 80) cache.delete(cache.keys().next().value as string);
  return result;
}

/** The (lat, lon) slice of a field at one depth index; 2D fields are returned as they are. */
export function level(source: Field, depthIndex: number): Float32Array {
  if (source.shape.length === 2) return source.data;
  const [, rows, columns] = source.shape;
  const k = Math.min(Math.max(depthIndex, 0), source.shape[0] - 1);
  return source.data.subarray(k * rows * columns, (k + 1) * rows * columns);
}

export function addDays(day: string, count: number): string {
  const date = new Date(`${day}T00:00:00Z`);
  date.setUTCDate(date.getUTCDate() + count);
  return date.toISOString().slice(0, 10);
}
