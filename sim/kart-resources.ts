/**
 * Reads a kart's real settings from the game resources instead of test
 * placeholders:
 *   - etc_/itemTable.kml (+ itemTable@cn.xml overlay): folder name and engine grade
 *   - kart_/<folder>/param@cn.xml (or param.xml): the visual config values the
 *     physics and the transform animation use
 * Defaults follow the release parser (generated/vehicle.js `cv`).
 */
import { closeSync, existsSync, fstatSync, mkdirSync, openSync, readFileSync, readSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { inflateSync } from "node:zlib";
import { KARTSIM_ROOT, MIRROR_DIR, importPath } from "./kartsim.ts";

const SRC = path.join(KARTSIM_ROOT, "client/src");
const { Rho5Reader } = await importPath(path.join(SRC, "codecs/rho5.ts"));
const { x1: parseXml, j0: attribute } = await importPath(path.join(SRC, "generated/formats.js"));

export type { KartVisual } from "../../KartSim/client/src/kartai/replay-core.ts";
import type { KartVisual } from "../../KartSim/client/src/kartai/replay-core.ts";

export interface KartResources {
  kartId: number;
  folder: string;
  engineGrade: number;
  visual: KartVisual;
  /** param.xml StartForwardAccelFactorItem / …Speed (0 when absent): the base of a flying pet's start acceleration. */
  startAccelFactorItem: number;
  startAccelFactorSpeed: number;
}

let index: any;
const readers = new Map<string, any>();

export function archiveIndex(): any {
  return index ??= JSON.parse(
    inflateSync(readFileSync(path.join(MIRROR_DIR, "__p3553/archive-index"))).toString("utf8"),
    (_key, value) => value && typeof value === "object" && typeof value.$u8 === "string"
      ? Uint8Array.from(Buffer.from(value.$u8, "base64")) : value,
  );
}

function dataPack(name: string): any {
  let reader = readers.get(name);
  if (reader) return reader;
  const group = archiveIndex().rho5.find((g: any) => g.name.toLowerCase() === name);
  if (!group) throw new Error(`資源索引裡沒有 ${name}`);
  // Read only the byte ranges asked for: the packs are hundreds of MB.
  reader = new Rho5Reader(group, group.parts.map((part: any) => {
    const file = path.join(MIRROR_DIR, "p3553", part.name);
    const fd = openSync(file, "r");
    const size = fstatSync(fd).size;
    closeSync(fd);
    const read = (start: number, end: number) => {
      const handle = openSync(file, "r");
      try {
        const buffer = new Uint8Array(Math.max(0, end - start));
        readSync(handle, buffer, 0, buffer.length, start);
        return buffer.buffer;
      } finally { closeSync(handle); }
    };
    return {
      name: part.name, size,
      arrayBuffer: async () => read(0, size),
      slice: (start = 0, end = size) => ({ arrayBuffer: async () => read(start, end) }),
    };
  }));
  readers.set(name, reader);
  return reader;
}

/** Find a file in any DataPack by its virtual path. */
export async function readVirtual(virtualPath: string): Promise<Uint8Array | undefined> {
  for (const group of archiveIndex().rho5) {
    const reader = dataPack(group.name.toLowerCase());
    const record = reader.files.find((f: any) => f.path.toLowerCase() === virtualPath.toLowerCase());
    if (record) return reader.readRecord(record);
  }
  return undefined;
}

let kartTable: Promise<Map<number, { folder?: string; engineGrade?: number }>> | undefined;

/** kart rows of the item table, with the CN overlay applied. */
function kartRows(): Promise<Map<number, { folder?: string; engineGrade?: number }>> {
  return kartTable ??= (async () => {
    const rows = new Map<number, { folder?: string; engineGrade?: number }>();
    for (const file of ["etc_/itemTable.kml", "etc_/itemTable@cn.xml"]) {
      const bytes = await readVirtual(file);
      if (!bytes) continue;
      for (const node of parseXml(bytes).root.children) {
        if (node.name !== "kart") continue;
        const id = Number(attribute(node, "id"));
        const row = rows.get(id) ?? {};
        const name = attribute(node, "name");
        const grade = attribute(node, "engineGrade");
        if (name) row.folder = name;
        if (grade !== undefined) row.engineGrade = Number(grade);
        rows.set(id, row);
      }
    }
    return rows;
  })();
}

/** The kart folder may differ in case or be missing from the table; fall back to the param files. */
function findFolder(name: string | undefined): string | undefined {
  if (!name) return undefined;
  const lower = `kart_/${name.toLowerCase()}/`;
  for (const group of archiveIndex().rho5) {
    const hit = group.files.find((f: any) => (f.path ?? "").toLowerCase().startsWith(lower));
    if (hit) return hit.path.split("/")[1];
  }
  return undefined;
}

const CACHE_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), ".cache");

/** Kart settings, cached in sim/.cache so training workers never open the packs. */
export async function loadKartResources(kartId: number): Promise<KartResources> {
  const cacheFile = path.join(CACHE_DIR, `kart-${kartId}.json`);
  if (existsSync(cacheFile)) {
    const cached = JSON.parse(readFileSync(cacheFile, "utf8"));
    if (cached.startAccelFactorItem !== undefined) return cached;   // older caches lack the start factors
  }
  const resources = await readKartResources(kartId);
  mkdirSync(CACHE_DIR, { recursive: true });
  writeFileSync(cacheFile, JSON.stringify(resources, null, 2));
  return resources;
}

async function readKartResources(kartId: number): Promise<KartResources> {
  const row = (await kartRows()).get(kartId);
  const folder = findFolder(row?.folder);
  if (!folder) throw new Error(`找不到 ${kartId} 號車的資源（itemTable 沒有它的資料夾名稱）`);
  // The release reads param@cn.xml when it exists, otherwise param.xml.
  const bytes = await readVirtual(`kart_/${folder}/param@cn.xml`) ?? await readVirtual(`kart_/${folder}/param.xml`);
  if (!bytes) throw new Error(`kart_/${folder} 沒有 param.xml`);
  const root = parseXml(bytes).root;
  const text = (key: string) => attribute(root, key) as string | undefined;
  const number = (key: string, fallback: number) => {
    const value = text(key);
    return value !== undefined && /^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/.test(value.trim())
      ? Number(value) : fallback;
  };
  const bool = (key: string, fallback: boolean) => {
    const value = text(key);
    return value === undefined ? fallback : /^(true|1)$/i.test(value.trim());
  };
  return {
    kartId, folder,
    engineGrade: row?.engineGrade ?? 0,
    startAccelFactorItem: Math.fround(number("StartForwardAccelFactorItem", 0)),
    startAccelFactorSpeed: Math.fround(number("StartForwardAccelFactorSpeed", 0)),
    visual: {
      transformTime: Math.trunc(number("TransformTime", 0)),
      autoChargeLowSpeed: Math.fround(number("autoChargeLowSpeed", 999999)),
      isTransformAutoCharge: bool("isTransformAutoCharge", true),
      wheelPosition: Math.fround(number("WheelPosition", 0.8)),
      driftGaugeReset: bool("DriftGaugeReset", true),
    },
  };
}
