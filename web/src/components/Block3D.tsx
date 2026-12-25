/** The 3D temperature block: a horizontal slice on top, vertical cuts on the four sides.
 *
 * Longitude runs east (x), latitude north (-z), depth down (-y). Meshes carry one colour per vertex,
 * so the slices sit at the true depth levels and missing water simply leaves a hole.
 */
import { OrbitControls, Text, Line } from "@react-three/drei";
import { Canvas, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import type { Field, Meta, Observation } from "../api";
import { colour, type Scale } from "../color";
import Volume from "./Volume";

export interface Cut {
  latLow: number;
  latHigh: number;
  lonLow: number;
  lonHigh: number;
}

interface Props {
  meta: Meta;
  field: Field;
  scale: Scale;
  depthIndex: number;
  cut: Cut;
  exaggeration: number;
  linearDepth: boolean;
  showLayers: boolean;
  opacity: number;
  isotherm: number | null;
  observations: Observation[];
  currents: { u: Float32Array; v: Float32Array } | null;
  path: { lat: number; lon: number }[] | null;
  volume: boolean;
  drawRange: [number, number]; // part of the colour range the volume shows
  onPick: (observation: Observation) => void;
  onPoint: (lat: number, lon: number) => void;
}

const WIDTH = 24; // world units spanned by the full longitude range

function useScene(meta: Meta, exaggeration: number, linearDepth: boolean) {
  return useMemo(() => {
    const west = meta.lon[0];
    const south = meta.lat[0];
    const unit = WIDTH / (meta.lon[meta.lon.length - 1] - west);
    const deepest = meta.depths[meta.depths.length - 1];
    const height = 3.2 * exaggeration;
    return {
      x: (lon: number) => (lon - west) * unit - WIDTH / 2,
      z: (lat: number) => -((lat - south) * unit) + ((meta.lat[meta.lat.length - 1] - south) * unit) / 2,
      // a square-root axis gives the upper ocean, where the structure is, more room
      y: (depth: number) => -height * (linearDepth ? depth / deepest : Math.sqrt(depth / deepest)),
      depthAt: (y: number) => deepest * (linearDepth ? -y / height : (y / height) ** 2),
    };
  }, [meta, exaggeration, linearDepth]);
}

/** A mesh over a grid of points (rows x columns), skipping any triangle with a missing corner. */
function gridGeometry(
  rows: number,
  columns: number,
  point: (r: number, c: number) => [number, number, number] | null,
  value: (r: number, c: number) => number,
  scale: Scale,
): THREE.BufferGeometry {
  const positions = new Float32Array(rows * columns * 3);
  const colours = new Float32Array(rows * columns * 3);
  const present = new Uint8Array(rows * columns);
  const shade = new THREE.Color();
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < columns; c++) {
      const k = r * columns + c;
      const where = point(r, c);
      const v = value(r, c);
      if (!where || !Number.isFinite(v)) continue;
      present[k] = 1;
      positions.set(where, k * 3);
      const [red, green, blue] = colour(v, scale);
      shade.setRGB(red / 255, green / 255, blue / 255, THREE.SRGBColorSpace);
      colours.set([shade.r, shade.g, shade.b], k * 3);
    }
  }
  const indices: number[] = [];
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < columns - 1; c++) {
      const a = r * columns + c;
      const b = a + 1;
      const d = a + columns;
      const e = d + 1;
      if (present[a] && present[b] && present[d]) indices.push(a, b, d);
      if (present[b] && present[e] && present[d]) indices.push(b, e, d);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colours, 3));
  geometry.setIndex(indices);
  return geometry;
}

function Surface({ geometry, opacity = 1, onClick }: { geometry: THREE.BufferGeometry; opacity?: number; onClick?: (e: ThreeEvent<MouseEvent>) => void }) {
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <mesh geometry={geometry} onClick={onClick}>
      <meshBasicMaterial vertexColors side={THREE.DoubleSide} transparent={opacity < 1} opacity={opacity} depthWrite={opacity >= 1} toneMapped={false} />
    </mesh>
  );
}

/** Depth (m) where the column first cools below the isotherm, per cell. */
export function isothermDepth(field: Field, depths: number[], value: number): Float32Array {
  const [levels, rows, columns] = field.shape;
  const out = new Float32Array(rows * columns).fill(NaN);
  for (let k = 0; k < rows * columns; k++) {
    for (let d = 1; d < levels; d++) {
      const above = field.data[(d - 1) * rows * columns + k];
      const below = field.data[d * rows * columns + k];
      if (!Number.isFinite(above) || !Number.isFinite(below)) break;
      if (above >= value && below < value) {
        out[k] = depths[d - 1] + ((above - value) / (above - below)) * (depths[d] - depths[d - 1]);
        break;
      }
    }
  }
  return out;
}

function Scene(props: Props) {
  const { meta, field, scale, depthIndex, cut, isotherm, observations, currents, path } = props;
  const scene = useScene(meta, props.exaggeration, props.linearDepth);
  const [levels, rows, columns] = field.shape.length === 3 ? field.shape : [1, ...field.shape];
  const depths = meta.depths.slice(0, levels);
  const at = (k: number, i: number, j: number) => field.data[k * rows * columns + i * columns + j];
  const latCount = cut.latHigh - cut.latLow + 1;
  const lonCount = cut.lonHigh - cut.lonLow + 1;
  const top = Math.min(depthIndex, levels - 1);

  const slab = (k: number) =>
    gridGeometry(
      latCount,
      lonCount,
      (r, c) => [scene.x(meta.lon[cut.lonLow + c]), scene.y(depths[k]), scene.z(meta.lat[cut.latLow + r])],
      (r, c) => at(k, cut.latLow + r, cut.lonLow + c),
      scale,
    );

  const faces = useMemo(() => {
    const below = levels - top;
    const alongLon = (i: number) =>
      gridGeometry(
        below,
        lonCount,
        (r, c) => [scene.x(meta.lon[cut.lonLow + c]), scene.y(depths[top + r]), scene.z(meta.lat[i])],
        (r, c) => at(top + r, i, cut.lonLow + c),
        scale,
      );
    const alongLat = (j: number) =>
      gridGeometry(
        below,
        latCount,
        (r, c) => [scene.x(meta.lon[j]), scene.y(depths[top + r]), scene.z(meta.lat[cut.latLow + c])],
        (r, c) => at(top + r, cut.latLow + c, j),
        scale,
      );
    return [alongLon(cut.latLow), alongLon(cut.latHigh), alongLat(cut.lonLow), alongLat(cut.lonHigh)];
  }, [field, scale, top, cut, scene]);

  const lid = useMemo(() => slab(top), [field, scale, top, cut, scene]);
  const layers = useMemo(
    () => (props.showLayers ? depths.map((_, k) => k).filter((k) => k > top).map(slab) : []),
    [field, scale, top, cut, scene, props.showLayers],
  );

  const sheet = useMemo(() => {
    if (isotherm === null || levels < 2) return null;
    const depth = isothermDepth(field, depths, isotherm);
    return gridGeometry(
      latCount,
      lonCount,
      (r, c) => {
        const d = depth[(cut.latLow + r) * columns + cut.lonLow + c];
        return Number.isFinite(d) ? [scene.x(meta.lon[cut.lonLow + c]), scene.y(d), scene.z(meta.lat[cut.latLow + r])] : null;
      },
      (r, c) => depth[(cut.latLow + r) * columns + cut.lonLow + c],
      { palette: "viridis", min: 0, max: 200, log: false },
    );
  }, [field, isotherm, cut, scene]);

  const curtain = useMemo(() => {
    if (!path || path.length < 2 || levels < 2) return null;
    const cells = path.map((p) => [
      Math.round((p.lat - meta.lat[0]) / (meta.lat[1] - meta.lat[0])),
      Math.round((p.lon - meta.lon[0]) / (meta.lon[1] - meta.lon[0])),
    ]);
    return gridGeometry(
      levels,
      path.length,
      (r, c) => [scene.x(path[c].lon), scene.y(depths[r]), scene.z(path[c].lat)],
      (r, c) => {
        const [i, j] = cells[c];
        return i >= 0 && i < rows && j >= 0 && j < columns ? at(r, i, j) : NaN;
      },
      scale,
    );
  }, [field, scale, path, scene]);

  const arrows = useMemo(() => {
    if (!currents) return null;
    const points: number[] = [];
    for (let i = cut.latLow; i <= cut.latHigh; i += 4) {
      for (let j = cut.lonLow; j <= cut.lonHigh; j += 4) {
        const u = currents.u[i * columns + j];
        const v = currents.v[i * columns + j];
        if (!Number.isFinite(u) || !Number.isFinite(v)) continue;
        const from = [scene.x(meta.lon[j]), scene.y(depths[top]) + 0.02, scene.z(meta.lat[i])];
        const to = [from[0] + u * 0.6, from[1], from[2] - v * 0.6];
        // a short barb on each side of the tip shows the direction
        const barb = (side: number) => [to[0] - u * 0.18 + side * v * 0.1, from[1], to[2] + v * 0.18 + side * u * 0.1];
        points.push(...from, ...to, ...to, ...barb(1), ...to, ...barb(-1));
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
    return geometry;
  }, [currents, cut, top, scene]);

  const extent = useMemo(
    () => ({
      x: [scene.x(meta.lon[cut.lonLow]), scene.x(meta.lon[cut.lonHigh])] as [number, number],
      y: [scene.y(depths[levels - 1]), scene.y(depths[top])] as [number, number],
      z: [scene.z(meta.lat[cut.latHigh]), scene.z(meta.lat[cut.latLow])] as [number, number],
    }),
    [cut, top, scene],
  );

  const pickPoint = (event: ThreeEvent<MouseEvent>) => {
    if (event.delta > 4) return; // a drag that rotated the view, not a click
    event.stopPropagation();
    const lon = meta.lon[0] + ((event.point.x - scene.x(meta.lon[0])) / (scene.x(meta.lon[meta.lon.length - 1]) - scene.x(meta.lon[0]))) * (meta.lon[meta.lon.length - 1] - meta.lon[0]);
    const lat = meta.lat[0] + ((event.point.z - scene.z(meta.lat[0])) / (scene.z(meta.lat[meta.lat.length - 1]) - scene.z(meta.lat[0]))) * (meta.lat[meta.lat.length - 1] - meta.lat[0]);
    props.onPoint(lat, lon);
  };

  const visible = observations.filter(
    (o) => o.lat >= meta.lat[cut.latLow] && o.lat <= meta.lat[cut.latHigh] && o.lon >= meta.lon[cut.lonLow] && o.lon <= meta.lon[cut.lonHigh],
  );
  const west = scene.x(meta.lon[cut.lonLow]);
  const south = scene.z(meta.lat[cut.latLow]);

  return (
    <group position={[0, 1.4 * props.exaggeration, 0]}>
      <Surface geometry={lid} opacity={props.volume ? 0.12 : isotherm !== null ? 0.35 : props.opacity} onClick={pickPoint} />
      {props.volume && field.shape.length === 3 && top < levels - 1 ? (
        <Volume
          field={field}
          scale={scale}
          extent={extent}
          rows={[cut.latLow, cut.latHigh]}
          columns={[cut.lonLow, cut.lonHigh]}
          depthAt={scene.depthAt}
          depths={depths}
          opacity={props.opacity}
          drawRange={props.drawRange}
        />
      ) : (
        faces.map((geometry, k) => <Surface key={k} geometry={geometry} opacity={isotherm !== null ? 0.5 : props.opacity} />)
      )}
      {layers.map((geometry, k) => (
        <Surface key={k} geometry={geometry} opacity={0.18} />
      ))}
      {sheet && <Surface geometry={sheet} />}
      {curtain && <Surface geometry={curtain} />}
      {arrows && (
        <lineSegments geometry={arrows}>
          <lineBasicMaterial color="#111111" />
        </lineSegments>
      )}
      {visible.slice(0, 600).map((o) => (
        <group key={`${o.table}-${o.platform}-${o.cycle}`} position={[scene.x(o.lon), scene.y(depths[top]), scene.z(o.lat)]}>
          <mesh
            onClick={(event) => {
              event.stopPropagation();
              props.onPick(o);
            }}
          >
            <sphereGeometry args={[0.11, 12, 12]} />
            <meshBasicMaterial color={o.kind === "argo" ? "#ffffff" : "#ff4fd8"} />
          </mesh>
          <Line points={[[0, 0, 0], [0, scene.y(Math.min(o.max_depth, depths[levels - 1])) - scene.y(depths[top]), 0]]} color="#ffffff" lineWidth={0.6} />
        </group>
      ))}
      {[0, 50, 100, 200, 500, 1000]
        .filter((d) => d >= depths[top] && d <= depths[levels - 1])
        .map((d) => (
          <Text key={d} position={[west - 0.5, scene.y(d), south]} fontSize={0.35} color="#cfe3f5" anchorX="right">
            {`${d} m`}
          </Text>
        ))}
      <Text position={[0, scene.y(depths[levels - 1]) - 0.5, south + 0.4]} fontSize={0.4} color="#cfe3f5">
        {`${meta.lon[cut.lonLow].toFixed(1)}°E – ${meta.lon[cut.lonHigh].toFixed(1)}°E`}
      </Text>
      <Text position={[west - 0.6, 0.5, scene.z((meta.lat[cut.latLow] + meta.lat[cut.latHigh]) / 2)]} rotation={[0, Math.PI / 2, 0]} fontSize={0.4} color="#cfe3f5">
        {`${meta.lat[cut.latLow].toFixed(1)}°N – ${meta.lat[cut.latHigh].toFixed(1)}°N`}
      </Text>
    </group>
  );
}

/** Step the camera back in a narrow panel, so the whole width of the block stays in view. */
function FitCamera() {
  const camera = useThree((state) => state.camera);
  const size = useThree((state) => state.size);
  const invalidate = useThree((state) => state.invalidate);
  useEffect(() => {
    const back = Math.max(1, (1.5 * size.height) / size.width);
    camera.position.set(6 * back, 12 * back, 18 * back);
    camera.lookAt(0, 0, 0);
    invalidate();
  }, [camera, size.width, size.height, invalidate]);
  return null;
}

export default function Block3D(props: Props) {
  return (
    <Canvas camera={{ position: [6, 12, 18], fov: 40 }} dpr={[1, 2]} frameloop="demand">
      <color attach="background" args={["#0b1622"]} />
      <FitCamera />
      <Scene {...props} />
      <OrbitControls makeDefault enableDamping={false} />
    </Canvas>
  );
}
