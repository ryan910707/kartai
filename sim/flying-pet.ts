/**
 * Flying pets (飛寵): their stats from flyingPet_<folder>.rho/param@cn.bml, as
 * the release reads them (generated/library.js x4 / U20). Training uses a pet
 * from the strongest start-acceleration tier (StartForwardAccelItem/Speed 1300,
 * no other stats); the 21 pets of that tier are identical in physics.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { K } from "./kartsim.ts";
import { readArchiveFile } from "./load-track.ts";

/** Default pet: dragon (flyingPet #30), StartForwardAccel 1300 / 1300. */
export const DEFAULT_FLYING_PET = "dragon";

export interface FlyingPetStats {
  folder: string;
  dragFactor: number; forwardAccel: number; driftEscapeForce: number; cornerDrawFactor: number;
  normalBoosterTime: number; itemBoosterTime: number; teamBoosterTime: number;
  startForwardAccelItem: number; startForwardAccelSpeed: number;
}

const KEYS: Record<string, keyof FlyingPetStats> = {
  DragFactor: "dragFactor", ForwardAccelForce: "forwardAccel", DriftEscapeForce: "driftEscapeForce",
  CornerDrawFactor: "cornerDrawFactor", NormalBoosterTime: "normalBoosterTime", ItemBoosterTime: "itemBoosterTime",
  TeamBoosterTime: "teamBoosterTime", StartForwardAccelItem: "startForwardAccelItem",
  StartForwardAccelSpeed: "startForwardAccelSpeed",
};

const CACHE_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), ".cache");

/** A pet's stats, cached in sim/.cache so training workers never open the packs. */
export async function loadFlyingPet(folder: string): Promise<FlyingPetStats> {
  if (!/^[\w-]+$/.test(folder)) throw new Error(`飛寵名稱無效：${folder}`);
  const cacheFile = path.join(CACHE_DIR, `pet-${folder}.json`);
  if (existsSync(cacheFile)) return JSON.parse(readFileSync(cacheFile, "utf8"));
  const xml = K.decodeBinaryXml(await readArchiveFile(`flyingPet_${folder}.rho`, "param@cn.bml"));
  const stats = { folder } as FlyingPetStats;
  for (const [key, field] of Object.entries(KEYS)) {
    const text = xml.attributes?.find((a: any) => a.name === key)?.value;
    const value = text === undefined || String(text).trim() === "" ? 0 : Number(text);
    if (!Number.isFinite(value)) throw new Error(`飛寵 ${folder} 的 ${key} 無效`);
    (stats as any)[field] = Math.fround(value);
  }
  mkdirSync(CACHE_DIR, { recursive: true });
  writeFileSync(cacheFile, JSON.stringify(stats, null, 2));
  return stats;
}
