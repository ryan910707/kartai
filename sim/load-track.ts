/**
 * Loads a track from the p3553 mirror without rendering and builds the
 * collision and route world the physics runs against.
 */
import { readFile } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { K, MIRROR_DIR } from "./kartsim.ts";

export interface Vec3 { x: number; y: number; z: number }
export interface RouteFrame { position: Vec3; forward: Vec3; up: Vec3 }
export interface RouteSection { frames: RouteFrame[]; length: number; surface: string }

export interface TrackBundle {
  trackId: string;
  laps: number;
  /** Sum of route section lengths: roughly one lap in metres. */
  lapLength: number;
  sections: RouteSection[];
  start: RouteFrame;
  /** KartSim track world (`_L`). One world can serve many karts. */
  world: any;
}

/** Why a track cannot be trained headlessly, or an empty list when it can. */
export function trainabilityIssues(road: any): string[] {
  const issues: string[] = [];
  if ((road.deferredRoadTriangles ?? []).length > 0)
    issues.push(`有 ${road.deferredRoadTriangles.length} 個需要畫面才能處理的路面三角形（可能是會動的路面）`);
  if ((road.roadIssues ?? []).length > 0)
    issues.push(`有 ${road.roadIssues.length} 個尚未支援的路面類型`);
  if (road.collisionTriangles.some((t: any) => K.isRailDescriptor(t.roadDescriptor)))
    issues.push("有軌道（rail）路面，環境還沒支援");
  return issues;
}

function memorySource(name: string, bytes: Uint8Array) {
  const copy = (part: Uint8Array) => Uint8Array.from(part).buffer;
  return {
    name, size: bytes.length,
    arrayBuffer: async () => copy(bytes),
    slice: (start = 0, end = bytes.length) => ({
      arrayBuffer: async () => copy(bytes.subarray(start, end)),
    }),
  };
}

let indexesPromise: Promise<any> | undefined;
function archiveIndexes(): Promise<any> {
  return indexesPromise ??= (async () => {
    const manifest = K.parseResourceManifest(JSON.parse(
      await readFile(path.join(MIRROR_DIR, "__p3553/resources"), "utf8")), "p3553");
    const bytes = await readFile(path.join(MIRROR_DIR, "__p3553/archive-index"));
    return K.decodeArchiveIndex(Readable.toWeb(Readable.from([bytes])), manifest);
  })();
}

export async function readArchiveFile(archiveName: string, fileName: string): Promise<Uint8Array> {
  const index = (await archiveIndexes()).rho.find((entry: any) => entry.name === archiveName);
  if (!index) throw new Error(`資源索引裡找不到 ${archiveName}`);
  const bytes = new Uint8Array(await readFile(path.join(MIRROR_DIR, "p3553", archiveName)));
  const reader = new K.RhoReader(memorySource(archiveName, bytes), index);
  const file = reader.files.find((f: any) =>
    path.posix.basename(f.path.toLowerCase()) === fileName.toLowerCase());
  if (!file) throw new Error(`${archiveName} 裡沒有 ${fileName}`);
  return reader.readRecord(file);
}

/** Lap count from the release track table (`track_common.rho` → `track@zz.bml`). */
export async function readLapCount(trackId: string): Promise<number> {
  const table = K.decodeBinaryXml(await readArchiveFile("track_common.rho", "track@zz.bml"));
  const attr = (node: any, name: string) =>
    node.attributes.find((a: any) => a.name === name)?.value;
  const node = table.children.find((n: any) => n.name === "track" && attr(n, "id") === trackId);
  const laps = Number(node && attr(node, "laps"));
  if (!Number.isInteger(laps) || laps <= 0) throw new Error(`賽道表裡找不到 ${trackId} 的圈數`);
  return laps;
}

function buildWorld(trackId: string, road: any, laps: number): any {
  K.installWorldOverrides(K.TrackWorld);
  const data = {
    resourceVersion: "p3553", trackId,
    sections: road.sections, firstSection: road.firstSection, lastSection: road.lastSection,
    start: road.start, collisionTriangles: road.collisionTriangles,
    movingRoadTriangles: [], obstacleAnimators: [], eventRuntimes: [],
    roadIssues: [], deferredRoadTriangles: [], runtimeIssues: [], lapTarget: laps,
  };
  return K.createTrackWorld(K.TrackWorld, data, new K.SceneGroup(), undefined,
    { object: new K.SceneGroup() }, { object: new K.SceneGroup() }, {
      makeGroup: () => new K.SceneGroup(),
      p3553ObbQuery: K.p3553ObbQuery, legacyObbQuery: () => false,
      isRailDescriptor: K.isRailDescriptor, movingDescriptorIssue: K.movingDescriptorIssue,
      makeStaticSurface: (triangles: unknown, query: unknown) =>
        new K.StaticTrackSurface(triangles, query, {
          p3553ObbQuery: K.p3553ObbQuery, p3553ObbBounds: K.p3553ObbBounds,
          roadDescriptorIssue: K.roadDescriptorIssue,
        }),
      makeMovingSurface: () => { throw new Error("這張賽道有會動的路面，無法無畫面訓練"); },
      makeObstacleSurface: (t: unknown, q: unknown) => new K.ObstacleSurface(t, q, K.p3553ObbQuery),
    });
}

/** Decode `track_<id>.rho/track.1s`, check it can run headless, and build its world. */
export async function loadTrack(trackId: string): Promise<TrackBundle> {
  const model = K.decodeModel(await readArchiveFile(`track_${trackId}.rho`, "track.1s"));
  const road = K.extractRoad(model, "time-attack");
  const issues = trainabilityIssues(road);
  if (issues.length > 0) throw new Error(`${trackId} 不能無畫面訓練：${issues.join("；")}`);
  const laps = await readLapCount(trackId);
  return {
    trackId, laps,
    lapLength: road.sections.reduce((sum: number, s: RouteSection) => sum + s.length, 0),
    sections: road.sections,
    start: road.start,
    world: buildWorld(trackId, road, laps),
  };
}
