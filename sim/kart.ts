/** Builds a KartSim vehicle (`AL`) from the release spec tables and the kart's own resources. */
import { K } from "./kartsim.ts";
import { loadKartResources } from "./kart-resources.ts";
import { PLACEHOLDER_COLLISION, type KartCollision, type KartVisual } from "../../KartSim/client/src/kartai/replay-core.ts";

/** Default kart for all training: 1587 疾影 迅 (the reference project's kart family). */
export const DEFAULT_KART_ID = 1587;

export interface KartConfig {
  /** Kart item id in the release spec table. */
  kartId: number;
  /** Speed class used for the spec lookup (7 = 标准, the time-attack table). */
  speedClass: number;
  /** From the item table; >6 enables the dual booster, 9 the charger. */
  engineGrade: number;
  /** From the kart's param@cn.xml / param.xml. */
  visual: KartVisual;
  /**
   * Collision box, as the game builds it (vehicle/load-vehicle-asset.ts →
   * generated/library.js `el`, `v90`): half width = min(footprintExtent0, 0.98),
   * half length = footprintExtent1, both from the kart's spec row. A kart
   * whose spec has no footprint would need its 3D model; it falls back to the
   * placeholder box with a warning.
   */
  collision: KartCollision;
}

/** Real collision box from the spec's footprint, or undefined when the spec has none. */
export function specCollision(kartId: number, speedClass = 7): KartCollision | undefined {
  const spec = K.bundledVehicleSpecCatalog().lookup(kartId, speedClass).spec;
  const width = Math.fround(spec.footprintExtent0 ?? 0);
  const length = Math.fround(spec.footprintExtent1 ?? 0);
  if (width === 0 || length === 0) return undefined;
  return { rawHalfWidth: Math.min(width, Math.fround(0.98)), rawHalfLength: length, scaleX: 1, scaleY: 1, rawHeight: 1 };
}

/** A kart's config with its real engine grade and visual settings read from the game resources. */
export async function resolveKartConfig(kartId: number = DEFAULT_KART_ID, speedClass = 7): Promise<KartConfig> {
  const resources = await loadKartResources(kartId);
  return {
    kartId, speedClass,
    engineGrade: resources.engineGrade,
    visual: resources.visual,
    collision: collisionFor(kartId, speedClass),
  };
}

function collisionFor(kartId: number, speedClass: number): KartCollision {
  const real = specCollision(kartId, speedClass);
  if (real) return real;
  console.warn(`[kartai] ${kartId} 號車的規格沒有碰撞箱尺寸，改用佔位值 0.9 × 1.5`);
  return { ...PLACEHOLDER_COLLISION };
}

export const DEFAULT_KART: KartConfig = await resolveKartConfig(DEFAULT_KART_ID);

/**
 * `charger: false` turns off the engine-grade-9 charger (充能器), which the
 * game enables after 5 nitros. Training leaves it off for now.
 */
export function createKart(config: KartConfig = DEFAULT_KART, options: { charger?: boolean } = {}): any {
  const spec = K.bundledVehicleSpecCatalog().lookup(config.kartId, config.speedClass).spec;
  const tuning = K.vehiclePhysicsParameters(spec, config.visual, config.engineGrade);
  if (options.charger === false) tuning.chargerEnabled = false;
  // Time attack: no team booster (the constructor's later flags stay off).
  return new K.Vehicle(tuning, config.collision);
}
