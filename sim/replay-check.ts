/**
 * Re-run a kartai .ksv from its key log (KARTAI_KEYS/2) with the shared
 * stepping code and compare it with the checkpoints recorded in training:
 * the same check the in-game true replay makes, without a browser.
 *
 *   npm run replay-check -- runs/<name>/replays/best.ksv [trackId]   (from kartai/)
 */
import { readFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { K } from "./kartsim.ts";
import { loadTrack, type TrackBundle } from "./load-track.ts";
import { createKart } from "./kart.ts";
import { decodeKsv } from "./ksv.ts";
import {
  COUNTDOWN_MS, KeyLogPlayer, PLACEHOLDER_COLLISION, RaceStepper, parseKeyLog, type KartaiKeyLog,
} from "../../KartSim/client/src/kartai/replay-core.ts";
import { resolveKartConfig } from "./kart.ts";

export interface RerunResult {
  finishMs: number | undefined;
  maxDeviation: number;
  maxDeviationAtMs: number;
  checkpointsChecked: number;
}

/** Re-run a key log on a fresh kart, as the true replay does in the browser. */
export async function rerunKeyLog(track: TrackBundle, log: KartaiKeyLog): Promise<RerunResult> {
  // v1 logs (before 2026-11-30): 32 ms frames, placeholder box, charger off, kart 1587.
  const sim = log.sim ?? {
    ...(await resolveKartConfig(1587)), collision: { ...PLACEHOLDER_COLLISION }, charger: false,
    frameMs: 32, tickMs: log.dt, laps: track.laps,
  };
  const kart = createKart({ kartId: sim.kartId, speedClass: sim.speedClass, engineGrade: sim.engineGrade,
    visual: sim.visual, collision: sim.collision, flyingPet: sim.flyingPet }, { charger: sim.charger });
  kart.cancelControls();
  kart.resetFromRouteFrame(track.start);
  track.world.resetRouteState(kart, kart.body.position);
  const coordinator = new K.NormalRaceCoordinator("solo", track.world, kart, undefined,
    { isSoloMode: () => true, isMultiplayerMode: () => false });
  const stepper = new RaceStepper(kart, coordinator, {
    frameMs: sim.frameMs, tickMs: sim.tickMs, visual: sim.visual, laps: sim.laps,
  });
  stepper.begin(11_000, true);
  const player = new KeyLogPlayer(log, stepper);
  player.checkStart();
  const lastKey = log.k.length ? log.k[log.k.length - 2]! : 0;
  const endClock = Math.max(lastKey, (log.finish ?? 0) + COUNTDOWN_MS) + 2000;
  while (stepper.finishClockMs === undefined && stepper.clockMs < endClock) player.frame();
  coordinator.dispose?.();
  return {
    finishMs: stepper.finishClockMs === undefined ? undefined : stepper.finishClockMs - COUNTDOWN_MS,
    maxDeviation: player.maxDeviation, maxDeviationAtMs: player.maxDeviationAtMs,
    checkpointsChecked: player.checkpointsChecked,
  };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const file = process.argv[2];
  if (!file) throw new Error("用法：npm run replay-check -- <file.ksv> [trackId]");
  const decoded = await decodeKsv(new Uint8Array(await readFile(file)), process.argv[3] ?? "village_I04");
  const trackId = process.argv[3] ?? "village_I04";
  const log = parseKeyLog(decoded.description);
  if (!log) throw new Error(`${path.basename(file)} 不是 kartai 的回放（沒有 KARTAI_KEYS）`);
  const track = await loadTrack(trackId);
  const result = await rerunKeyLog(track, log);
  const recorded = log.finish ?? decoded.bestTimeMs;
  console.log(`${path.basename(file)}：${log.sim ? "v2" : "v1（沒有檢查點）"}，${log.sim?.frameMs ?? 32} ms 一幀`);
  console.log(`  紀錄成績 ${(recorded / 1000).toFixed(3)} s，重跑成績 ${
    result.finishMs === undefined ? "沒完賽" : (result.finishMs / 1000).toFixed(3) + " s"}`);
  if (log.chk) console.log(`  檢查點 ${result.checkpointsChecked} 個，最大偏差 ${result.maxDeviation.toFixed(4)} m` +
    (result.maxDeviation > 0 ? `（${result.maxDeviationAtMs} ms）` : ""));
}
