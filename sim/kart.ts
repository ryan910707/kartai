/** Builds a KartSim vehicle (`AL`) from the release spec tables and the kart's own resources. */
import { K } from "./kartsim.ts";
import { loadKartResources } from "./kart-resources.ts";
import { loadFlyingPet } from "./flying-pet.ts";
import {
  PLACEHOLDER_COLLISION, flyingPetStartAccel, simSpec, type FlyingPetStart, type KartCollision, type KartVisual,
} from "../../KartSim/client/src/kartai/replay-core.ts";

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
  /** Flying pet (飛寵) and its start accelerations; absent = no pet. */
  flyingPet?: FlyingPetStart;
}

/** Real collision box from the spec's footprint, or undefined when the spec has none. */
export function specCollision(kartId: number, speedClass = 7): KartCollision | undefined {
  const spec = K.bundledVehicleSpecCatalog().lookup(kartId, speedClass).spec;
  const width = Math.fround(spec.footprintExtent0 ?? 0);
  const length = Math.fround(spec.footprintExtent1 ?? 0);
  if (width === 0 || length === 0) return undefined;
  return { rawHalfWidth: Math.min(width, Math.fround(0.98)), rawHalfLength: length, scaleX: 1, scaleY: 1, rawHeight: 1 };
}

/**
 * A kart's config with its real engine grade and visual settings read from the
 * game resources, optionally with a flying pet (folder name, e.g. "dragon").
 * Only pets whose stats are start accelerations alone are supported.
 */
export async function resolveKartConfig(kartId: number = DEFAULT_KART_ID, speedClass = 7,
  flyingPet?: string): Promise<KartConfig> {
  const resources = await loadKartResources(kartId);
  const config: KartConfig = {
    kartId, speedClass,
    engineGrade: resources.engineGrade,
    visual: resources.visual,
    collision: collisionFor(kartId, speedClass),
  };
  if (flyingPet) {
    const pet = await loadFlyingPet(flyingPet);
    const other = pet.dragFactor || pet.forwardAccel || pet.driftEscapeForce || pet.cornerDrawFactor ||
      pet.normalBoosterTime || pet.itemBoosterTime || pet.teamBoosterTime;
    if (other) throw new Error(`飛寵 ${flyingPet} 除了起步加速還有其他能力，目前只支援純起步加速的飛寵`);
    const spec = K.bundledVehicleSpecCatalog().lookup(kartId, speedClass).spec;
    config.flyingPet = {
      folder: flyingPet,
      startForwardAccelItem: flyingPetStartAccel(resources.startAccelFactorItem, spec.forwardAccel, pet.startForwardAccelItem),
      startForwardAccelSpeed: flyingPetStartAccel(resources.startAccelFactorSpeed, spec.forwardAccel, pet.startForwardAccelSpeed),
    };
  }
  return config;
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
  const spec = simSpec(K.bundledVehicleSpecCatalog().lookup(config.kartId, config.speedClass).spec, config);
  const tuning = K.vehiclePhysicsParameters(spec, config.visual, config.engineGrade);
  if (options.charger === false) tuning.chargerEnabled = false;
  // Time attack: no team booster (the constructor's later flags stay off).
  return new K.Vehicle(tuning, config.collision);
}
