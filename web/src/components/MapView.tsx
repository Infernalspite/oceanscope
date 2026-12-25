/** Flat map of one depth with observation markers. Click for a column; shift-drag or two clicks in
 * section mode to draw a vertical section.
 */
import { OrthographicView } from "@deck.gl/core";
import { BitmapLayer, LineLayer, PathLayer, ScatterplotLayer, TextLayer } from "@deck.gl/layers";
import DeckGL from "@deck.gl/react";
import { useMemo, useState } from "react";
import type { Meta, Observation } from "../api";
import { fieldImage, type Scale } from "../color";
import type { Marker } from "./Globe";

interface Props {
  meta: Meta;
  data: Float32Array;
  scale: Scale;
  observations: Observation[];
  currents: { u: Float32Array; v: Float32Array } | null;
  highlight: Uint8Array | null;
  sectionMode: boolean;
  section: [[number, number], [number, number]] | null;
  tracks: { name: string; path: [number, number][] }[];
  markers: Marker[];
  opacity: number;
  onPick: (observation: Observation) => void;
  onPoint: (lat: number, lon: number) => void;
  onSection: (ends: [[number, number], [number, number]]) => void;
}

export default function MapView(props: Props) {
  const { meta, data, scale } = props;
  const rows = meta.lat.length;
  const columns = meta.lon.length;
  const half = (meta.lat[1] - meta.lat[0]) / 2;
  const bounds: [number, number, number, number] = [
    meta.lon[0] - half,
    meta.lat[0] - half,
    meta.lon[columns - 1] + half,
    meta.lat[rows - 1] + half,
  ];
  const image = useMemo(() => fieldImage(data, rows, columns, scale), [data, scale]);
  const [start, setStart] = useState<[number, number] | null>(null);

  const arrows = useMemo(() => {
    const out: { from: [number, number]; to: [number, number] }[] = [];
    if (!props.currents) return out;
    for (let i = 0; i < rows; i += 4) {
      for (let j = 0; j < columns; j += 4) {
        const u = props.currents.u[i * columns + j];
        const v = props.currents.v[i * columns + j];
        if (!Number.isFinite(u) || !Number.isFinite(v)) continue;
        const from: [number, number] = [meta.lon[j], meta.lat[i]];
        const to: [number, number] = [from[0] + u * 1.5, from[1] + v * 1.5];
        const barb = (side: number): [number, number] => [to[0] - u * 0.45 - side * v * 0.25, to[1] - v * 0.45 + side * u * 0.25];
        out.push({ from, to }, { from: to, to: barb(1) }, { from: to, to: barb(-1) });
      }
    }
    return out;
  }, [props.currents]);

  const flagged = useMemo(() => {
    const out: [number, number][] = [];
    if (!props.highlight) return out;
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < columns; j++) if (props.highlight[i * columns + j]) out.push([meta.lon[j], meta.lat[i]]);
    }
    return out;
  }, [props.highlight]);

  const layers = [
    new BitmapLayer({ id: "field", image, bounds, opacity: props.opacity, textureParameters: { minFilter: "nearest", magFilter: "nearest" } }),
    new ScatterplotLayer<[number, number]>({
      id: "flagged",
      data: flagged,
      getPosition: (p) => p,
      getFillColor: [20, 20, 20, 150],
      getRadius: 0.07,
      radiusUnits: "common",
    }),
    new LineLayer<{ from: [number, number]; to: [number, number] }>({
      id: "currents",
      data: arrows,
      getSourcePosition: (d) => d.from,
      getTargetPosition: (d) => d.to,
      getColor: [10, 10, 10, 200],
      getWidth: 1,
    }),
    new PathLayer<{ name: string; path: [number, number][] }>({
      id: "tracks",
      data: props.tracks,
      getPath: (d) => d.path,
      getColor: [255, 255, 255, 230],
      getWidth: 2,
      widthUnits: "pixels",
    }),
    new PathLayer<{ path: [number, number][] }>({
      id: "section",
      data: props.section ? [{ path: props.section }] : [],
      getPath: (d) => d.path,
      getColor: [255, 80, 80],
      getWidth: 3,
      widthUnits: "pixels",
    }),
    new ScatterplotLayer<Observation>({
      id: "observations",
      data: props.observations,
      getPosition: (o) => [o.lon, o.lat],
      getFillColor: (o) => (o.kind === "argo" ? [255, 255, 255] : [255, 79, 216]),
      getLineColor: [0, 0, 0],
      stroked: true,
      // line widths default to metres, which on this flat map means whole degrees
      getLineWidth: 1,
      lineWidthUnits: "pixels",
      getRadius: 5,
      radiusUnits: "pixels",
      pickable: true,
    }),
    new ScatterplotLayer<Marker>({
      id: "markers",
      data: props.markers,
      getPosition: (p) => [p.lon, p.lat],
      getFillColor: [255, 176, 0],
      getLineColor: [0, 0, 0],
      stroked: true,
      getLineWidth: 2,
      lineWidthUnits: "pixels",
      getRadius: 9,
      radiusUnits: "pixels",
    }),
    new TextLayer<Marker>({
      id: "marker-labels",
      data: props.markers,
      getPosition: (p) => [p.lon, p.lat],
      getText: (p) => p.label,
      getSize: 13,
      getColor: [0, 0, 0],
      getPixelOffset: [0, -18],
    }),
  ];

  // the zoom at which the whole area fits the panel, whatever its size (1 map unit is 1 degree)
  const [size, setSize] = useState({ width: 0, height: 0 });
  const view = useMemo(() => {
    const fit = Math.min(size.width / (bounds[2] - bounds[0]), size.height / (bounds[3] - bounds[1]));
    return {
      target: [(bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2, 0] as [number, number, number],
      zoom: fit > 0 ? Math.log2(fit * 0.96) : 3,
    };
  }, [size.width, size.height, meta]);

  return (
    <DeckGL
      views={new OrthographicView({ flipY: false })}
      initialViewState={view}
      onResize={setSize}
      controller
      layers={layers}
      onClick={(info) => {
        if (info.layer?.id === "observations" && info.object) {
          props.onPick(info.object as Observation);
          return;
        }
        if (!info.coordinate) return;
        const [lon, lat] = info.coordinate as [number, number];
        if (props.sectionMode) {
          if (start) {
            props.onSection([start, [lon, lat]]);
            setStart(null);
          } else {
            setStart([lon, lat]);
          }
        } else {
          props.onPoint(lat, lon);
        }
      }}
      getTooltip={({ object, coordinate }) => {
        if (object && "platform" in (object as object)) {
          const o = object as Observation;
          return `${o.kind} ${o.platform} cycle ${o.cycle}\n${o.time.slice(0, 10)}`;
        }
        if (!coordinate) return null;
        const [lon, lat] = coordinate;
        const i = Math.floor((lat - bounds[1]) / (2 * half));
        const j = Math.floor((lon - bounds[0]) / (2 * half));
        if (i < 0 || j < 0 || i >= rows || j >= columns) return null;
        const value = data[i * columns + j];
        return Number.isFinite(value) ? `${lat.toFixed(2)}°N ${lon.toFixed(2)}°E\n${value.toFixed(2)}` : null;
      }}
    />
  );
}
