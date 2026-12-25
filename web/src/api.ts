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
