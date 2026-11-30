/**
 * Drive one official race with the scripted driver and report how it went.
 *
 *   npm run scripted -- [trackId]        (from kartai/)
 */
import { loadTrack } from "./load-track.ts";
import { KartEnv } from "./env.ts";
import { scriptedAction } from "./scripted-driver.ts";

const trackId = process.argv[2] ?? "village_I04";
const track = await loadTrack(trackId);
const env = new KartEnv(track);
env.reset({ official: true });

let totalReward = 0;
let wallTicks = 0;
let lastLap = 0;
const started = performance.now();
for (;;) {
  const result = env.step(scriptedAction(env));
  totalReward += result.reward;
  if (result.info.wallHit) wallTicks++;
  if (result.info.lap !== lastLap) {
    console.log(`  ${(result.info.raceTimeMs / 1000).toFixed(2).padStart(7)} s  進入第 ${result.info.lap} 圈  前進 ${result.info.progress.toFixed(1)} m`);
    lastLap = result.info.lap;
  }
  if (result.terminated || result.truncated) {
    const elapsed = performance.now() - started;
    const i = result.info;
    console.log(`\n結束原因：${i.endReason}`);
    if (i.finishTimeMs !== undefined) console.log(`完賽時間：${(i.finishTimeMs / 1000).toFixed(2)} s（網頁版成績）`);
    console.log(`前進距離：${i.progress.toFixed(1)} m（${track.laps} 圈約 ${(track.lapLength * track.laps).toFixed(0)} m）`);
    console.log(`累計獎勵：${totalReward.toFixed(1)}`);
    console.log(`撞牆步數：${wallTicks} / ${i.tick}`);
    console.log(`模擬耗時：${elapsed.toFixed(0)} ms，${(i.tick / (elapsed / 1000)).toFixed(0)} 步/秒`);
    break;
  }
}
