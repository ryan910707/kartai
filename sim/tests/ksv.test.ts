/**
 * M3 checks: a recorded race survives the trip to .ksv and back through the
 * game's own decoder. Run from kartai/: `npm test`.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { loadTrack } from "../load-track.ts";
import { KartEnv, COUNTDOWN_MS, TRACE_EVENT, type TraceFrame } from "../env.ts";
import { scriptedAction } from "../scripted-driver.ts";
import { decodeKeyLog, decodeKsv, traceToKsv } from "../ksv.ts";
import { rerunKeyLog } from "../replay-check.ts";
import { resolveKartConfig } from "../kart.ts";

const TRACK_ID = "village_I04";
const track = await loadTrack(TRACK_ID);

const env = new KartEnv(track);
env.reset({ official: true, recordTrace: true });
let last;
do last = env.step(scriptedAction(env));
while (!last.terminated && !last.truncated);
const frames = env.getTrace()!;
const finishMs = last.info.finishTimeMs!;
const bytes = await traceToKsv(frames, { trackId: TRACK_ID, kartId: env.config.kart.kartId, elapsedMs: finishMs,
  playerName: "Test", sim: env.replaySimConfig() });
const decoded = await decodeKsv(bytes, TRACK_ID);

/** World position of the trace at `timeMs`, linearly interpolated between steps. */
function traceAt(timeMs: number): TraceFrame["position"] {
  const i = Math.min(frames.length - 2, Math.floor(timeMs / 32));
  const a = frames[i]!, b = frames[i + 1]!;
  const f = (timeMs - a.timeMs) / (b.timeMs - a.timeMs);
  return {
    x: a.position.x + (b.position.x - a.position.x) * f,
    y: a.position.y + (b.position.y - a.position.y) * f,
    z: a.position.z + (b.position.z - a.position.z) * f,
  };
}

test("軌跡記錄：每一步一格，最後一格就是完賽那一步", () => {
  assert.equal(last.info.endReason, "finished");
  assert.equal(frames.length, last.info.tick + 1);
  // The timeline starts at the countdown, like the game's ghost recorder: GO is at 7000 ms.
  assert.equal(frames[0]!.timeMs, 0);
  assert.equal(frames.at(-1)!.timeMs, finishMs + COUNTDOWN_MS);
  assert.equal(frames.at(-1)!.lap, track.laps + 1);
});

test("KSV 檔頭：賽道、成績、車子、速度、玩家名稱", () => {
  assert.equal(decoded.trackName, TRACK_ID);
  assert.equal(decoded.bestTimeMs, finishMs);
  assert.equal(decoded.speed, 7);
  assert.equal(decoded.players.length, 1);
  assert.equal(decoded.players[0].playerName, "Test");
  assert.equal(decoded.players[0].equipment.kart, env.config.kart.kartId);
  assert.equal(decoded.records.length, 1);
});

test("KSV 影格：每 100 ms 一格，涵蓋整場", () => {
  const stamps = decoded.records[0].stamps;
  // begin() and the first update() both write t = 0, then one stamp per 100 ms grid point.
  assert.equal(stamps.length, Math.floor((finishMs + COUNTDOWN_MS) / 100) + 2);
  for (let i = 2; i < stamps.length; i++) assert.equal(stamps[i].time, i - 1);
});

test("KSV 影格：解碼後的位置與訓練軌跡吻合（誤差在量化精度內）", () => {
  const stamps = decoded.records[0].stamps;
  let worst = 0;
  for (const stamp of stamps.slice(1)) {
    // KSV coordinates: x = world.x × 10, y = −world.z × 10, z = (world.y − 590) × 50.
    const world = { x: stamp.x / 10, y: stamp.z / 50 + 590, z: -stamp.y / 10 };
    const expected = traceAt(stamp.time * 100);
    const horizontal = Math.hypot(world.x - expected.x, world.z - expected.z);
    worst = Math.max(worst, horizontal);
    assert.ok(horizontal < 0.25, `t=${stamp.time * 100} ms 水平誤差 ${horizontal.toFixed(3)} m`);
    assert.ok(Math.abs(world.y - expected.y) < 0.1, `t=${stamp.time * 100} ms 高度誤差`);
  }
  assert.ok(worst > 0, "比對應該真的有在進行");
});

test("KSV 影格：旋轉四元數是單位長度", () => {
  const stamps = decoded.records[0].stamps;
  for (const stamp of stamps.slice(1, 200)) {
    const w = stamp.w / 1e4, x = stamp.qx / 1e4, y = stamp.qy / 1e4, z = stamp.qz / 1e4;
    assert.ok(Math.abs(Math.hypot(w, x, y, z) - 1) < 0.01);
  }
});

test("KSV 時間軸：GO（第 7 秒）之前車子停在起點，之後才開始移動", () => {
  const stamps = decoded.records[0].stamps;
  const at = (ms: number) => stamps.find((s: any) => s.time * 100 >= ms)!;
  const start = stamps[1];
  for (const ms of [1000, 4000, 6900]) {
    const s = at(ms);
    assert.ok(Math.hypot(s.x - start.x, s.y - start.y) <= 1, `t=${ms} ms 不應移動`);
  }
  const moving = at(COUNTDOWN_MS + 1000);
  assert.ok(Math.hypot(moving.x - start.x, moving.y - start.y) > 100, "GO 後 1 秒應該已經離開起點（> 10 m）");
});

test("按鍵紀錄：寫在 .ksv 的 description，解碼後可以還原每一步按的鍵", () => {
  const log = decodeKeyLog(decoded.description);
  assert.ok(log, "description 裡應該有 KARTAI_KEYS");
  assert.equal(log.dt, 32);
  assert.equal(log.sim?.frameMs, 16);
  assert.equal(log.finish, finishMs);
  // Replay the change list and compare with every frame.
  let index = 0, state = -1;
  for (const frame of frames) {
    while (index < log.k.length && log.k[index]! <= frame.timeMs) { state = log.k[index + 1]!; index += 2; }
    const [s, t, d, b] = frame.keys;
    assert.equal(state, s + 3 * t + 9 * d + 18 * b, `t=${frame.timeMs}`);
  }
});

test("按鍵紀錄：GO 時按下油門、起步加速事件在 GO 附近", () => {
  const log = decodeKeyLog(decoded.description)!;
  const events: Array<[number, number]> = [];
  for (let i = 0; i < log.e.length; i += 2) events.push([log.e[i]!, log.e[i + 1]!]);
  const start = events.filter(([, bits]) => bits & TRACE_EVENT.startBoost);
  assert.equal(start.length, 1);
  assert.ok(Math.abs(start[0]![0] - COUNTDOWN_MS) <= 100, `起步加速在 ${start[0]![0]} ms`);
  // First time forward is held (throttle = 1 → state 3..5 when no drift/boost) is at the same step.
  let firstForward = -1;
  for (let i = 0; i < log.k.length; i += 2) {
    if (Math.floor((log.k[i + 1]! % 9) / 3) === 1) { firstForward = log.k[i]!; break; }
  }
  assert.equal(firstForward, start[0]![0]);
  assert.ok(decoded.description.length < 60_000, `按鍵紀錄長度 ${decoded.description.length}`);
});

test("真實回放：用 .ksv 的按鍵紀錄在新車上重跑，每個檢查點位置一樣、成績一樣", async () => {
  const log = decodeKeyLog(decoded.description)!;
  assert.ok(log.chk && log.chk.length > 100 * 6, "v2 應該有檢查點");
  const result = await rerunKeyLog(track, log);
  assert.equal(result.maxDeviation, 0);
  assert.equal(result.finishMs, finishMs);
});

test("真實回放：環境先跑過別局（訓練時的評估環境就是這樣），重跑仍然一模一樣", async () => {
  const reused = new KartEnv(track, { seed: 7 });
  reused.reset({ official: false });
  for (let i = 0; i < 200; i++) reused.step({ steer: i % 3, throttle: 1, drift: i % 7 === 0 ? 1 : 0, boost: i % 50 === 0 ? 1 : 0 });
  reused.reset({ official: true, recordTrace: true });
  let r;
  do r = reused.step(scriptedAction(reused));
  while (!r.terminated && !r.truncated);
  const ksv = await traceToKsv(reused.getTrace()!, { trackId: TRACK_ID, kartId: 1587,
    elapsedMs: r.info.finishTimeMs!, sim: reused.replaySimConfig() });
  const result = await rerunKeyLog(track, decodeKeyLog((await decodeKsv(ksv, TRACK_ID)).description)!);
  assert.equal(result.maxDeviation, 0);
  assert.equal(result.finishMs, r.info.finishTimeMs);
});

test("真實回放：帶飛寵的回放，重跑時也套用同樣的起步加速，偏差 0", async () => {
  const kart = await resolveKartConfig(1587, 7, "dragon");
  const petEnv = new KartEnv(track, { kart });
  petEnv.reset({ official: true, recordTrace: true });
  let r;
  do r = petEnv.step(scriptedAction(petEnv));
  while (!r.terminated && !r.truncated);
  const sim = petEnv.replaySimConfig();
  assert.equal(sim.flyingPet?.folder, "dragon");
  const ksv = await traceToKsv(petEnv.getTrace()!, { trackId: TRACK_ID, kartId: 1587,
    elapsedMs: r.info.finishTimeMs ?? r.info.raceTimeMs, sim });
  const log = decodeKeyLog((await decodeKsv(ksv, TRACK_ID)).description)!;
  assert.equal(log.sim?.flyingPet?.startForwardAccelItem, 3604);
  const result = await rerunKeyLog(track, log);
  assert.equal(result.maxDeviation, 0);
  assert.ok(result.checkpointsChecked > 10);
  // Without the pet the same keys drift off: the pet really is part of the re-run.
  const { flyingPet: _drop, ...noPet } = log.sim!;
  const off = await rerunKeyLog(track, { ...log, sim: noPet });
  assert.ok(off.maxDeviation > 1, `沒有飛寵時偏差 ${off.maxDeviation}`);
});

test("碰撞箱：1587 用規格表的真實尺寸，不是佔位值", () => {
  const c = env.config.kart.collision;
  assert.equal(c.rawHalfWidth, Math.fround(0.7209749817848206));
  assert.equal(c.rawHalfLength, Math.fround(0.9691219925880432));
});
