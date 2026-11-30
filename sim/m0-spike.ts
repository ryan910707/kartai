/**
 * M0 spike: load a track headless, drive full throttle for N seconds of game
 * time in 32 ms ticks, and report how fast the simulation runs.
 *
 * Run from KartSim/client:
 *   node --import ./src/physics/node-raw-test-hook.mjs --import tsx \
 *     ../../kartai/sim/m0-spike.ts [trackId] [seconds]
 */
import { readFile } from "node:fs/promises";
import path from "node:path";
import { Readable } from "node:stream";
import { fileURLToPath, pathToFileURL } from "node:url";

// Some generated modules touch `document` at import time (same stub as world.test.mjs).
(globalThis as any).document ??= { createElement: () => ({ relList: { supports: () => true } }) };

const CLIENT_SRC = "../../KartSim/client/src";
const { parseResourceManifest } = await import(pathToFileURL(`${CLIENT_SRC}/resources/manifest.ts`).href);
const { decodeArchiveIndex } = await import(pathToFileURL(`${CLIENT_SRC}/resources/archive-index.ts`).href);
const { RhoReader } = await import(pathToFileURL(`${CLIENT_SRC}/codecs/rho.ts`).href);
const { installWorldOverrides } = await import(pathToFileURL(`${CLIENT_SRC}/world/install.ts`).href);
const { createTrackWorld } = await import(pathToFileURL(`${CLIENT_SRC}/world/create-track-world.ts`).href);
const { StaticTrackSurface } = await import(pathToFileURL(`${CLIENT_SRC}/world/static-track-surface.ts`).href);
const { ObstacleSurface } = await import(pathToFileURL(`${CLIENT_SRC}/world/obstacle-surface.ts`).href);
const { y9, YW, Fl, Ri, Vm } = await import(pathToFileURL(`${CLIENT_SRC}/generated/formats.js`).href);
const { _L: TrackWorld } = await import(pathToFileURL(`${CLIENT_SRC}/generated/world.js`).href);
const { Oo, di0, AL } = await import(pathToFileURL(`${CLIENT_SRC}/generated/driving.js`).href);
const { T2 } = await import(pathToFileURL(`${CLIENT_SRC}/generated/vendor.js`).href);
const { NormalRaceCoordinator } = await import(pathToFileURL(`${CLIENT_SRC}/vehicle/normal-race-coordinator.ts`).href);
const { testTuning } = await import(pathToFileURL(`${CLIENT_SRC}/driving/item-test-fixtures.ts`).href);

const here = path.dirname(fileURLToPath(import.meta.url));
const MIRROR = path.resolve(here, "../../KartSim/mirror");
const TICK_MS = 32;

const trackId = process.argv[2] ?? "village_I04";
const seconds = Number(process.argv[3] ?? 10);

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

async function decodeTrack(id: string) {
  const manifest = parseResourceManifest(JSON.parse(
    await readFile(path.join(MIRROR, "__p3553/resources"), "utf8")), "p3553");
  const indexBytes = await readFile(path.join(MIRROR, "__p3553/archive-index"));
  const indexes = await decodeArchiveIndex(Readable.toWeb(Readable.from([indexBytes])) as any, manifest);
  const archiveName = `track_${id}.rho`;
  const index = indexes.rho.find((entry: any) => entry.name === archiveName);
  if (!index) throw new Error(`找不到 ${archiveName} 的索引`);
  const archive = memorySource(archiveName,
    new Uint8Array(await readFile(path.join(MIRROR, "p3553", archiveName))));
  const reader = new RhoReader(archive, index);
  const file = reader.files.find((f: any) => f.path.toLowerCase() === "track.1s");
  if (!file) throw new Error(`${archiveName} 裡沒有 track.1s`);
  return YW(y9(await reader.readRecord(file)), "time-attack");
}

function buildWorld(id: string, road: any, laps: number) {
  installWorldOverrides(TrackWorld);
  const data = {
    resourceVersion: "p3553", trackId: id,
    sections: road.sections, firstSection: road.firstSection, lastSection: road.lastSection,
    start: road.start, collisionTriangles: road.collisionTriangles,
    movingRoadTriangles: [], obstacleAnimators: [], eventRuntimes: [],
    roadIssues: road.roadIssues ?? [], deferredRoadTriangles: road.deferredRoadTriangles ?? [],
    runtimeIssues: [], lapTarget: laps,
  };
  const staticCtor = (triangles: any, query: any) => new StaticTrackSurface(triangles, query,
    { p3553ObbQuery: Oo, p3553ObbBounds: di0, roadDescriptorIssue: Vm });
  return createTrackWorld(TrackWorld, data as any, new T2(), undefined,
    { object: new T2() }, { object: new T2() }, {
      makeGroup: () => new T2(),
      p3553ObbQuery: Oo, legacyObbQuery: () => false,
      isRailDescriptor: Ri, movingDescriptorIssue: Fl,
      makeStaticSurface: staticCtor,
      makeMovingSurface: () => { throw new Error("此賽道有會動的路面，無法無畫面訓練"); },
      makeObstacleSurface: (t: any, q: any) => new ObstacleSurface(t, q, Oo),
    }) as any;
}

const throttle = {
  forward: 1, reverse: 0, steer: 0, rawSteer: 0, steeringInverted: false,
  rawDriftHeld: false, derivedDriftHeld: false, actionMarkerWord: 0,
};

const loadStart = performance.now();
const road = await decodeTrack(trackId);
const world = buildWorld(trackId, road, 3);
const loadMs = performance.now() - loadStart;

const totalLength = road.sections.reduce((sum: number, s: any) => sum + s.length, 0);
console.log(`賽道 ${trackId}`);
console.log(`  載入耗時          ${loadMs.toFixed(0)} ms`);
console.log(`  路線段數          ${road.sections.length}`);
console.log(`  一圈長度（估）    ${totalLength.toFixed(1)} m`);
console.log(`  碰撞三角形        ${road.collisionTriangles.length}`);
console.log(`  延後處理的路面    ${(road.deferredRoadTriangles ?? []).length}`);
console.log(`  起點              ${JSON.stringify(road.start.position)}`);

const kart = new AL(testTuning(373), { rawHalfWidth: 0.9, rawHalfLength: 1.5, scaleX: 1, scaleY: 1, rawHeight: 1 });
kart.resetFromRouteFrame(road.start);
world.resetRouteState(kart, kart.body.position);
const coordinator = new NormalRaceCoordinator("solo", world, kart, undefined,
  { isSoloMode: () => true, isMultiplayerMode: () => false });

let nowMs = 10_000;
coordinator.run(nowMs, throttle);   // first call only anchors the clock
const startDistance = world.getRouteState(kart).distance;
const ticks = Math.round(seconds * 1000 / TICK_MS);
let wallHits = 0;
const simStart = performance.now();
for (let i = 1; i <= ticks; i++) {
  nowMs += TICK_MS;
  const { route } = coordinator.run(nowMs, throttle);
  if (kart.runtime.collisionMotionHit) wallHits++;
  if (i % Math.round(1000 / TICK_MS) === 0) {
    const p = kart.body.position;
    console.log(`  t=${(i * TICK_MS / 1000).toFixed(1).padStart(4)}s  速度 ${kart.displaySpeedKmh().toFixed(1).padStart(6)} km/h  ` +
      `前進 ${(route.distance - startDistance).toFixed(1).padStart(7)} m  圈 ${route.lap}  ` +
      `位置 (${p.x.toFixed(1)}, ${p.y.toFixed(1)}, ${p.z.toFixed(1)})`);
  }
}
const simMs = performance.now() - simStart;
const gameMs = ticks * TICK_MS;

console.log(`\n模擬 ${gameMs / 1000} 秒遊戲時間（${ticks} 步 × ${TICK_MS} ms）`);
console.log(`  實際耗時          ${simMs.toFixed(1)} ms`);
console.log(`  倍速              ${(gameMs / simMs).toFixed(0)}×（單核心）`);
console.log(`  每秒步數          ${(ticks / (simMs / 1000)).toFixed(0)} 步/秒`);
console.log(`  撞牆的步數        ${wallHits}`);
console.log(`  記憶體（RSS）     ${(process.memoryUsage().rss / 1048576).toFixed(0)} MB`);
