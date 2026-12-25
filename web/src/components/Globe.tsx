/** The North Indian Ocean on a Cesium globe.
 *
 * The base map is the Natural Earth imagery shipped with Cesium, so no account or token is needed.
 * The chosen layer is draped over the project area; floats, currents and cyclone tracks sit on top.
 */
import {
  ArcType,
  buildModuleUrl,
  Cartesian2,
  Cartesian3,
  Cartographic,
  Color,
  ImageryLayer,
  Math as CesiumMath,
  PolylineArrowMaterialProperty,
  Rectangle,
  ScreenSpaceEventHandler,
  ScreenSpaceEventType,
  SingleTileImageryProvider,
  TileMapServiceImageryProvider,
  Viewer,
} from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import { useEffect, useRef } from "react";
import type { Meta, Observation } from "../api";
import { fieldImage, type Scale } from "../color";

export interface Track {
  name: string;
  path: [number, number][];
}

export interface Marker {
  lat: number;
  lon: number;
  label: string;
}

interface Props {
  meta: Meta;
  data: Float32Array;
  scale: Scale;
  opacity: number;
  observations: Observation[];
  currents: { u: Float32Array; v: Float32Array } | null;
  tracks: Track[];
  markers: Marker[];
  camera: [number, number, number] | null; // longitude, latitude, height in km
  onPick: (observation: Observation) => void;
  onPoint: (lat: number, lon: number) => void;
}

/** Cesium blends neighbouring pixels, so each cell is drawn large enough to stay a square. */
function enlarge(image: HTMLCanvasElement, factor: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = image.width * factor;
  canvas.height = image.height * factor;
  const context = canvas.getContext("2d")!;
  context.imageSmoothingEnabled = false;
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL();
}

export default function Globe(props: Props) {
  const { meta, data, scale, opacity } = props;
  const node = useRef<HTMLDivElement>(null);
  const viewer = useRef<Viewer | null>(null);
  const field = useRef<ImageryLayer | null>(null);
  const picks = useRef(new Map<string, Observation>());
  const latest = useRef(props);
  latest.current = props;

  useEffect(() => {
    const created = new Viewer(node.current!, {
      baseLayer: ImageryLayer.fromProviderAsync(
        TileMapServiceImageryProvider.fromUrl(buildModuleUrl("Assets/Textures/NaturalEarthII")),
        {},
      ),
      baseLayerPicker: false,
      geocoder: false,
      timeline: false,
      animation: false,
      navigationHelpButton: false,
      homeButton: false,
      infoBox: false,
      selectionIndicator: false,
      fullscreenButton: false,
      requestRenderMode: true,
    });
    created.camera.setView({ destination: Cartesian3.fromDegrees(75, 12, 7_000_000) });
    const handler = new ScreenSpaceEventHandler(created.scene.canvas);
    handler.setInputAction((click: ScreenSpaceEventHandler.PositionedEvent) => {
      const picked = created.scene.pick(click.position);
      const observation = picked?.id ? picks.current.get(picked.id.id) : undefined;
      if (observation) {
        latest.current.onPick(observation);
        return;
      }
      const position = created.camera.pickEllipsoid(click.position, created.scene.globe.ellipsoid);
      if (!position) return;
      const where = Cartographic.fromCartesian(position);
      latest.current.onPoint(CesiumMath.toDegrees(where.latitude), CesiumMath.toDegrees(where.longitude));
    }, ScreenSpaceEventType.LEFT_CLICK);
    viewer.current = created;
    return () => {
      handler.destroy();
      created.destroy();
      viewer.current = null;
      field.current = null;
    };
  }, []);

  // the field, draped over the project area; the old picture stays until the new one is ready
  useEffect(() => {
    const current = viewer.current;
    if (!current) return;
    let stale = false;
    const half = (meta.lat[1] - meta.lat[0]) / 2;
    const rectangle = Rectangle.fromDegrees(
      meta.lon[0] - half,
      meta.lat[0] - half,
      meta.lon[meta.lon.length - 1] + half,
      meta.lat[meta.lat.length - 1] + half,
    );
    const url = enlarge(fieldImage(data, meta.lat.length, meta.lon.length, scale), 8);
    void SingleTileImageryProvider.fromUrl(url, { rectangle }).then((provider) => {
      if (stale || current.isDestroyed()) return;
      const layer = current.imageryLayers.addImageryProvider(provider);
      layer.alpha = latest.current.opacity;
      if (field.current) current.imageryLayers.remove(field.current);
      field.current = layer;
      current.scene.requestRender();
    });
    return () => {
      stale = true;
    };
  }, [meta, data, scale]);

  useEffect(() => {
    if (field.current) field.current.alpha = opacity;
    viewer.current?.scene.requestRender();
  }, [opacity]);

  useEffect(() => {
    const current = viewer.current;
    if (!current) return;
    current.entities.removeAll();
    picks.current.clear();
    for (const o of props.observations.slice(0, 1500)) {
      const id = `${o.table}:${o.platform}:${o.cycle}`;
      if (picks.current.has(id)) continue;
      picks.current.set(id, o);
      current.entities.add({
        id,
        position: Cartesian3.fromDegrees(o.lon, o.lat),
        point: {
          pixelSize: 7,
          color: o.kind === "argo" ? Color.WHITE : Color.fromCssColorString("#ff4fd8"),
          outlineColor: Color.BLACK,
          outlineWidth: 1,
        },
      });
    }
    if (props.currents) {
      const columns = meta.lon.length;
      for (let i = 0; i < meta.lat.length; i += 5) {
        for (let j = 0; j < columns; j += 5) {
          const u = props.currents.u[i * columns + j];
          const v = props.currents.v[i * columns + j];
          if (!Number.isFinite(u) || !Number.isFinite(v) || Math.hypot(u, v) < 0.05) continue;
          current.entities.add({
            polyline: {
              positions: Cartesian3.fromDegreesArray([meta.lon[j], meta.lat[i], meta.lon[j] + u * 1.5, meta.lat[i] + v * 1.5]),
              width: 8,
              arcType: ArcType.GEODESIC,
              material: new PolylineArrowMaterialProperty(Color.BLACK.withAlpha(0.8)),
            },
          });
        }
      }
    }
    for (const track of props.tracks) {
      if (track.path.length < 2) continue;
      current.entities.add({
        polyline: { positions: Cartesian3.fromDegreesArray(track.path.flat()), width: 3, material: Color.WHITE },
      });
    }
    for (const marker of props.markers) {
      current.entities.add({
        position: Cartesian3.fromDegrees(marker.lon, marker.lat),
        point: { pixelSize: 12, color: Color.fromCssColorString("#ffb000"), outlineColor: Color.BLACK, outlineWidth: 2 },
        label: { text: marker.label, font: "13px sans-serif", pixelOffset: new Cartesian2(0, -16) },
      });
    }
    current.scene.requestRender();
  }, [meta, props.observations, props.currents, props.tracks, props.markers]);

  useEffect(() => {
    const current = viewer.current;
    if (!current || !props.camera) return;
    const [lon, lat, km] = props.camera;
    current.camera.flyTo({ destination: Cartesian3.fromDegrees(lon, lat, km * 1000), duration: 2 });
    current.scene.requestRender();
  }, [props.camera]);

  return <div ref={node} className="globe" />;
}
