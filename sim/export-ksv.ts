/**
 * Convert a replay JSON (runs/<name>/replays/*.json) into a .ksv ghost file.
 *
 *   npm run ksv -- ../../kartai/runs/<name>/replays/best.json [out.ksv]   (from kartai/)
 *
 * Without a replay argument it drives one race with the scripted driver and
 * exports that instead, which is handy for checking the replay pipeline.
 */
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { decodeKsv, traceToKsv } from "./ksv.ts";
import { DEFAULT_KART } from "./kart.ts";
import type { TraceFrame } from "./env.ts";
import type { ReplaySimConfig } from "../../KartSim/client/src/kartai/replay-core.ts";

const input = process.argv[2];
let frames: TraceFrame[];
let trackId: string;
let elapsedMs: number;
let kartId = DEFAULT_KART.kartId;
let playerName = "AI";
let output = process.argv[3];
let sim: ReplaySimConfig | undefined;

if (input && input !== "--scripted") {
  const replay = JSON.parse(await readFile(input, "utf8"));
  frames = replay.frames;
  trackId = replay.track;
  elapsedMs = replay.result.finishTimeMs ?? replay.result.raceTimeMs;
  kartId = replay.kartId ?? kartId;
  sim = replay.sim;
  output ??= input.replace(/\.json$/, ".ksv");
} else {
  const { loadTrack } = await import("./load-track.ts");
  const { KartEnv } = await import("./env.ts");
  const { scriptedAction } = await import("./scripted-driver.ts");
  trackId = process.argv[3] && !process.argv[3].endsWith(".ksv") ? process.argv[3] : "village_I04";
  const env = new KartEnv(await loadTrack(trackId));
  env.reset({ official: true, recordTrace: true });
  let result;
  do result = env.step(scriptedAction(env));
  while (!result.terminated && !result.truncated);
  if (result.info.endReason !== "finished") throw new Error(`規則型司機沒有完賽：${result.info.endReason}`);
  frames = env.getTrace()!;
  sim = env.replaySimConfig();
  elapsedMs = result.info.finishTimeMs!;
  playerName = "Scripted";
  output = path.resolve("../../kartai/runs", `scripted-${trackId}-${elapsedMs}.ksv`);
}

const bytes = await traceToKsv(frames, { trackId, kartId, elapsedMs, playerName, sim });
await writeFile(output!, bytes);

// Read it back with the game's own decoder as a check.
const decoded = await decodeKsv(bytes, trackId);
const stamps = decoded.records[0].stamps;
console.log(`已存成 ${output}`);
console.log(`  賽道 ${decoded.trackName}，成績 ${(decoded.bestTimeMs / 1000).toFixed(2)} s，` +
  `玩家 ${decoded.players[0].playerName}，車 ${decoded.players[0].equipment.kart}，速度 ${decoded.speed}`);
console.log(`  ${frames.length} 拍軌跡 → ${stamps.length} 格影子（每格 100 ms），檔案 ${(bytes.length / 1024).toFixed(1)} KB`);
