/**
 * Loads the KartSim client modules the headless environment needs.
 *
 * KartSim is not modified. Its sources are imported by relative path, and a
 * minimal `document` stub is installed first because some generated modules
 * read it at import time (the same stub KartSim's own world.test.mjs uses).
 * Static imports would run before the stub exists, so everything here is a
 * dynamic import.
 */
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

(globalThis as any).document ??= {
  createElement: () => ({ relList: { supports: () => true } }),
};

const here = path.dirname(fileURLToPath(import.meta.url));
export const KARTSIM_ROOT = path.resolve(here, "../../KartSim");
export const MIRROR_DIR = path.join(KARTSIM_ROOT, "mirror");
const SRC = path.join(KARTSIM_ROOT, "client/src");
/** Import a file by path; a file:// URL so absolute paths also work on Windows ("C:\\…"). */
export const importPath = (file: string) => import(pathToFileURL(file).href);
const load = (relative: string) => importPath(path.join(SRC, relative));

const [
  manifest, archiveIndex, rho, binaryXml, worldInstall, createWorld, staticSurface,
  obstacleSurface, formats, generatedWorld, generatedDriving, vendor, coordinator,
  input, physicsParameters, bundledPhysics,
] = await Promise.all([
  load("resources/manifest.ts"),
  load("resources/archive-index.ts"),
  load("codecs/rho.ts"),
  load("codecs/binary-xml.ts"),
  load("world/install.ts"),
  load("world/create-track-world.ts"),
  load("world/static-track-surface.ts"),
  load("world/obstacle-surface.ts"),
  load("generated/formats.js"),
  load("generated/world.js"),
  load("generated/driving.js"),
  load("generated/vendor.js"),
  load("vehicle/normal-race-coordinator.ts"),
  load("input/driving-input.ts"),
  load("driving/physics-parameters.ts"),
  load("physics/bundled.ts"),
]);

/**
 * The KartSim exports used by kartai. Short names such as `y9` or `AL` are the
 * release bundle's minified identifiers; KartSim keeps them for generated code.
 */
export const K = {
  // Resource decoding
  parseResourceManifest: manifest.parseResourceManifest,
  decodeArchiveIndex: archiveIndex.decodeArchiveIndex,
  RhoReader: rho.RhoReader,
  decodeBinaryXml: binaryXml.decodeBinaryXml,
  /** Decode a `.1s` model. */
  decodeModel: formats.y9,
  /** Extract road, route sections, collision triangles and start from a model. */
  extractRoad: formats.YW,
  isRailDescriptor: formats.Ri,
  movingDescriptorIssue: formats.Fl,
  roadDescriptorIssue: formats.Vm,
  // Track world
  installWorldOverrides: worldInstall.installWorldOverrides,
  createTrackWorld: createWorld.createTrackWorld,
  StaticTrackSurface: staticSurface.StaticTrackSurface,
  ObstacleSurface: obstacleSurface.ObstacleSurface,
  TrackWorld: generatedWorld._L,
  p3553ObbQuery: generatedDriving.Oo,
  p3553ObbBounds: generatedDriving.di0,
  SceneGroup: vendor.T2,
  NormalRaceCoordinator: coordinator.NormalRaceCoordinator,
  /** Body axes → quaternion, the conversion the game uses when recording ghosts. */
  bodyQuaternion: generatedWorld.PL as (axes: { right: unknown; forward: unknown; up: unknown }) =>
    { w: number; x: number; y: number; z: number },
  // Vehicle
  Vehicle: generatedDriving.AL,
  vehiclePhysicsParameters: physicsParameters.vehiclePhysicsParameters,
  bundledVehicleSpecCatalog: bundledPhysics.bundledVehicleSpecCatalog,
  // Input
  DrivingAction: input.DrivingAction as Record<string, number>,
  DrivingInputAccumulator: input.DrivingInputAccumulator,
};
