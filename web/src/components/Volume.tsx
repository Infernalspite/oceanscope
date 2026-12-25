/** Volume rendering of the block by ray marching through a 3D texture of the field.
 *
 * The field's uneven depth levels are resampled onto even steps of the block's vertical axis. Each
 * texel holds the value and whether there is water there, so that coasts and the seafloor stay sharp.
 */
import { useEffect, useMemo } from "react";
import * as THREE from "three";
import type { Field } from "../api";
import { paletteColour, position, type Scale } from "../color";

const LAYERS = 64;
const STEPS = 160;

export interface Extent {
  x: [number, number]; // west, east
  y: [number, number]; // bottom, top
  z: [number, number]; // north, south
}

interface Props {
  field: Field;
  scale: Scale;
  extent: Extent;
  rows: [number, number]; // first and last latitude index, south first
  columns: [number, number];
  depthAt: (y: number) => number; // depth in metres of a height in the scene
  depths: number[];
  opacity: number;
  drawRange: [number, number]; // only values in this part of the colour range are drawn, 0..1
}

const vertexShader = `
out vec3 vOrigin;
out vec3 vDirection;
void main() {
  vOrigin = vec3(inverse(modelMatrix) * vec4(cameraPosition, 1.0)).xyz;
  vDirection = position - vOrigin;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const fragmentShader = `
precision highp float;
precision highp sampler3D;
uniform sampler3D data;
uniform sampler2D lut;
uniform vec3 size;
uniform float opacity;
uniform vec2 range;
in vec3 vOrigin;
in vec3 vDirection;
out vec4 result;

void main() {
  vec3 ray = normalize(vDirection);
  vec3 inverse_ray = 1.0 / ray;
  vec3 a = (-0.5 * size - vOrigin) * inverse_ray;
  vec3 b = (0.5 * size - vOrigin) * inverse_ray;
  vec3 near = min(a, b);
  vec3 far = max(a, b);
  float start = max(max(max(near.x, near.y), near.z), 0.0);
  float stop = min(min(far.x, far.y), far.z);
  if (start >= stop) discard;
  float stride = (stop - start) / float(${STEPS});
  vec4 total = vec4(0.0);
  vec3 point = vOrigin + (start + 0.5 * stride) * ray;
  for (int i = 0; i < ${STEPS}; i++) {
    vec2 texel = texture(data, point / size + 0.5).rg;
    if (texel.g > 0.5) {
      float value = texel.r / texel.g;
      if (value >= range.x && value <= range.y) {
        float alpha = clamp(opacity * stride * 0.6, 0.0, 1.0);
        total.rgb += (1.0 - total.a) * alpha * texture(lut, vec2(value, 0.5)).rgb;
        total.a += (1.0 - total.a) * alpha;
        if (total.a > 0.98) break;
      }
    }
    point += stride * ray;
  }
  if (total.a < 0.01) discard;
  result = vec4(total.rgb / total.a, total.a);
}
`;

export default function Volume({ field, scale, extent, rows, columns, depthAt, depths, opacity, drawRange }: Props) {
  const [, , width] = field.shape;
  const height = field.shape[1];
  const across = columns[1] - columns[0] + 1;
  const along = rows[1] - rows[0] + 1;

  const texture = useMemo(() => {
    const data = new Uint8Array(across * LAYERS * along * 2);
    for (let n = 0; n < LAYERS; n++) {
      const depth = depthAt(extent.y[0] + ((n + 0.5) / LAYERS) * (extent.y[1] - extent.y[0]));
      let k = 0;
      while (k < depths.length - 2 && depths[k + 1] < depth) k++;
      const weight = Math.min(Math.max((depth - depths[k]) / (depths[k + 1] - depths[k]), 0), 1);
      for (let r = 0; r < along; r++) {
        const i = rows[1] - r; // the texture starts in the north
        for (let c = 0; c < across; c++) {
          const cell = i * width + columns[0] + c;
          const above = field.data[k * height * width + cell];
          const below = field.data[(k + 1) * height * width + cell];
          const value = weight === 0 ? above : above + weight * (below - above);
          if (!Number.isFinite(value)) continue;
          const offset = (r * LAYERS * across + n * across + c) * 2;
          data[offset] = Math.round(Math.min(Math.max(position(value, scale), 0), 1) * 255);
          data[offset + 1] = 255;
        }
      }
    }
    const made = new THREE.Data3DTexture(data, across, LAYERS, along);
    made.format = THREE.RGFormat;
    made.type = THREE.UnsignedByteType;
    made.minFilter = THREE.LinearFilter;
    made.magFilter = THREE.LinearFilter;
    made.unpackAlignment = 1;
    made.needsUpdate = true;
    return made;
  }, [field, scale, extent, rows[0], rows[1], columns[0], columns[1], depthAt, depths.length]);

  const lut = useMemo(() => {
    const data = new Uint8Array(256 * 4);
    for (let n = 0; n < 256; n++) data.set([...paletteColour(scale.palette, n / 255), 255], n * 4);
    const made = new THREE.DataTexture(data, 256, 1, THREE.RGBAFormat);
    made.minFilter = THREE.LinearFilter;
    made.magFilter = THREE.LinearFilter;
    made.needsUpdate = true;
    return made;
  }, [scale.palette]);

  const size = useMemo(
    () => new THREE.Vector3(extent.x[1] - extent.x[0], extent.y[1] - extent.y[0], extent.z[1] - extent.z[0]),
    [extent],
  );
  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        glslVersion: THREE.GLSL3,
        uniforms: {
          data: { value: texture },
          lut: { value: lut },
          size: { value: size },
          opacity: { value: opacity },
          range: { value: new THREE.Vector2(...drawRange) },
        },
        vertexShader,
        fragmentShader,
        side: THREE.BackSide, // the far faces stay visible when the camera is inside
        transparent: true,
        depthWrite: false,
      }),
    [texture, lut, size, opacity, drawRange[0], drawRange[1]],
  );

  useEffect(() => () => texture.dispose(), [texture]);
  useEffect(() => () => lut.dispose(), [lut]);
  useEffect(() => () => material.dispose(), [material]);

  return (
    <mesh
      position={[(extent.x[0] + extent.x[1]) / 2, (extent.y[0] + extent.y[1]) / 2, (extent.z[0] + extent.z[1]) / 2]}
      material={material}
    >
      <boxGeometry args={[size.x, size.y, size.z]} />
    </mesh>
  );
}
