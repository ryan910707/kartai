/**
 * M3.6 P0/P1: charger off, corner map, skill observations, skill counters,
 * the new reward terms, and practice-start options. Run from kartai/: `npm test`.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { loadTrack } from "../load-track.ts";
import { KartEnv, OBS_SIZE } from "../env.ts";
import { findCorners, lapDistance, cornerAt } from "../corners.ts";
import { scriptedAction } from "../scripted-driver.ts";
import type { KartAction } from "../input-bridge.ts";

const track = await loadTrack("village_I04");
const THROTTLE: KartAction = { steer: 0, throttle: 1, drift: 0, boost: 0 };
/** The skill block is the last 15 observation values. */
const SKILL = OBS_SIZE - 15;

function launch(env: KartEnv, ticks: number) {
  env.reset({ official: true });
  while (env.msToGo > 0) env.step({ ...THROTTLE, throttle: env.msToGo <= 100 ? 1 : 0 });
  for (let i = 0; i < ticks; i++) env.step(THROTTLE);
}

/** Put one nitro in stock and fire it (after the start boost). */
function fireNitro(env: KartEnv) {
  env.kart.runtime.committedGauge = env.kart.tuning.driftMaxGauge;
  env.step(THROTTLE);
  return env.step({ ...THROTTLE, boost: 1 });
}

test("充能器：預設關閉（1587 引擎等級 9 原本會開）", () => {
  const off = new KartEnv(track);
  assert.equal(off.kart.runtime.chargerEnabled, false);
  const on = new KartEnv(track, { charger: true });
  assert.equal(on.kart.runtime.chargerEnabled, true);
});

test("彎道：城鎮運河每圈 5 個彎，全部右彎，各轉 30°–95°", () => {
  const map = findCorners(track, 1);
  assert.equal(map.corners.length, 5);
  for (const c of map.corners) {
    const deg = c.turn * 180 / Math.PI;
    assert.ok(deg < -30 && deg > -95, `corner ${c.start}: ${deg}°`);
    assert.ok(c.end > c.start && c.end - c.start < 120);
  }
  assert.ok(Math.abs(map.lapLength - track.lapLength) < 1e-6);
});

test("彎道：出彎緩衝（after）讓曲率結束後幾公尺仍算同一個彎", () => {
  const map = findCorners(track, 1);
  const c = map.corners[0]!;
  assert.equal(cornerAt(map, c.end + 10), -1, "沒有緩衝時出彎就是直線");
  assert.equal(cornerAt(map, c.end + 10, 0, 50), 0);
  assert.equal(cornerAt(map, c.end + 60, 0, 50), -1, "緩衝之外又是直線");
});

test("彎道：起點的圈內距離接近一圈的終點（起點在最後一段）", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  const d = lapDistance(env.corners, env.world.getRouteState(env.kart));
  assert.ok(d > env.corners.lapLength - 30, `start at ${d}`);
  assert.equal(cornerAt(env.corners, d), -1);
});

test("觀測值：63 維；噴射時氮氣狀態、剩餘時間正確，二段時切換", () => {
  assert.equal(OBS_SIZE, 63);
  const env = new KartEnv(track);
  launch(env, 60);
  const obs = fireNitro(env).observation;
  assert.equal(obs.length, OBS_SIZE);
  assert.equal(obs[SKILL + 8], 1, "nitro one-hot");
  assert.ok(obs[SKILL + 10]! > 0.9, `boost left ${obs[SKILL + 10]}`);
  let o = obs;
  for (let i = 0; i < 35; i++) o = env.step(THROTTLE).observation;   // ~1.1 s: dual stage
  assert.equal(env.kart.runtime.physicsState, 10);
  assert.equal(o[SKILL + 8], 0);
  assert.equal(o[SKILL + 9], 1, "dual one-hot");
  assert.ok(o[SKILL + 10]! < obs[SKILL + 10]!, "boost time counts down");
});

test("觀測值：甩尾中、甩尾時間、未結算集氣會增加", () => {
  const env = new KartEnv(track);
  launch(env, 60);
  let o = env.step({ steer: 2, throttle: 1, drift: 1, boost: 0 }).observation;
  for (let i = 0; i < 10; i++) o = env.step({ steer: 2, throttle: 1, drift: 1, boost: 0 }).observation;
  assert.equal(o[SKILL + 1], 1, "drifting");
  assert.ok(o[SKILL + 2]! > 0.15, `drift time ${o[SKILL + 2]}`);
  assert.ok(o[SKILL + 3]! > 0, "pending gauge");
  assert.notEqual(o[SKILL], 0, "slip angle");
});

test("技巧指標：一局結束時回報氮氣時間、彎道與甩尾", () => {
  const env = new KartEnv(track, { raceTimeLimit: 40 });
  env.reset({ official: true });
  let last;
  for (let i = 0; i < 3000; i++) {
    last = env.step(scriptedAction(env));
    if (last.terminated || last.truncated) break;
  }
  const skill = last!.info.skill!;
  assert.ok(skill, "skill stats on the last step");
  assert.ok(skill.raceTicks > 1000);
  assert.ok(skill.cornersPassed >= 4, `corners ${skill.cornersPassed}`);
  assert.equal(skill.cornersDrifted, 0, "the scripted driver never drifts");
  assert.equal(skill.nitroTicks, 0, "and never fires nitro");
});

test("技巧指標：按住 ↑ 噴射時放開 ↑ 會取消，記成 nitroCancels", () => {
  const env = new KartEnv(track, { raceTimeLimit: 4 });
  launch(env, 60);
  fireNitro(env);
  env.step({ ...THROTTLE, throttle: 0 });
  assert.equal(env.kart.runtime.physicsState, 0, "release ↑ cancels the nitro");
  let r;
  do r = env.step(THROTTLE); while (!r.terminated && !r.truncated);
  assert.equal(r.info.skill!.nitroCancels, 1);
  assert.equal(r.info.skill!.boostPresses, 1);
  assert.ok(r.info.skill!.nitroTicks >= 1);
});

test("R1 氮氣覆蓋獎勵：噴射中每秒加 nitroReward 公尺", () => {
  const make = (nitroReward: number) => {
    const env = new KartEnv(track, { nitroReward, wallPenalty: 0 });
    launch(env, 60);
    fireNitro(env);
    return env.step(THROTTLE).reward;
  };
  const diff = make(10) - make(0);
  assert.ok(Math.abs(diff - 10 * 0.032) < 1e-6, `diff ${diff}`);
});

test("R2 即時集氣：甩尾當下就有集氣獎勵", () => {
  const run = (gaugeReward: number) => {
    const env = new KartEnv(track, { gaugeReward, gaugeRewardLive: true, wallPenalty: 0 });
    launch(env, 60);
    let total = 0;
    for (let i = 0; i < 8; i++) total += env.step({ steer: 2, throttle: 1, drift: 1, boost: 0 }).reward;
    return { total, pending: env.kart.runtime.pendingGauge, max: env.kart.tuning.driftMaxGauge };
  };
  // Same physics either way; the drift has not ended, yet its charge is already paid.
  const live = run(100), none = run(0);
  assert.ok(live.pending > 0, "still drifting, gauge pending");
  assert.ok(Math.abs(live.total - none.total - 100 * live.pending / live.max) < 1e-3,
    `paid ${live.total - none.total} for pending ${100 * live.pending / live.max}`);
});

test("R5 彎道甩尾獎勵：每個彎第一次甩尾時給一次", () => {
  const env = new KartEnv(track, { cornerDriftReward: 50, wallPenalty: 0,
    cornerStartProbability: 1, cornerLeadMeters: 5, practiceSpeedKmh: 100 });
  env.reset({ official: false });
  const d = lapDistance(env.corners, env.world.getRouteState(env.kart));
  assert.ok(cornerAt(env.corners, d, 10) >= 0, "starts inside the corner's lead-in");
  const rewards: number[] = [];
  for (let i = 0; i < 6; i++) rewards.push(env.step({ steer: 2, throttle: 1, drift: 1, boost: 0 }).reward);
  assert.equal(rewards.filter(r => r > 25).length, 1, `rewards ${rewards.map(r => r.toFixed(1))}`);
});

test("練習局：可設定開局氮氣數和起步速度", () => {
  const env = new KartEnv(track, { practiceNitros: 2, practiceSpeedKmh: 150 });
  env.reset({ official: false });
  assert.deepEqual(env.kart.runtime.speedSlots, [6, 6]);
  const r = env.step(THROTTLE);
  assert.ok(r.info.speedKmh > 130, `speed ${r.info.speedKmh}`);
  assert.equal(env.step({ ...THROTTLE, boost: 1 }).info.boostUses, 1);
});

const DRIFT_RIGHT: KartAction = { steer: 2, throttle: 1, drift: 1, boost: 0 };

/** Sum of rewards over `ticks` drifting steps after `setup`, with the given config. */
function driftReward(config: object, setup: (env: KartEnv) => void, ticks = 8) {
  const env = new KartEnv(track, { gaugeReward: 100, gaugeRewardLive: true, wallPenalty: 0, ...config });
  setup(env);
  let total = 0, last;
  for (let i = 0; i < ticks; i++) { last = env.step(DRIFT_RIGHT); total += last.reward; }
  return { total, env };
}

test("集氣情境：直線上手上有氣時甩尾不給集氣獎勵，開始甩尾還會扣分", () => {
  // After the start boost, on the first straight, with one nitro in stock.
  const withNitro = (env: KartEnv) => { launch(env, 60); env.kart.runtime.speedSlots[0] = 6; };
  const gated = driftReward({ gaugeRewardContext: true, straightDriftPenalty: 1 }, withNitro);
  const open = driftReward({ gaugeRewardContext: false }, withNitro);
  assert.ok(gated.env.kart.runtime.pendingGauge > 0, "the drift did charge");
  const gaugePart = open.total - gated.total;
  assert.ok(gaugePart > 1, `gauge reward withheld: ${gaugePart}`);
  // Same physics, so the only other difference is the 1 m penalty for starting the drift.
  const noPenalty = driftReward({ gaugeRewardContext: true }, withNitro);
  assert.ok(Math.abs(noPenalty.total - gated.total - 1) < 1e-6);
});

test("集氣情境：直線上沒氣時甩尾（斷位）照樣給集氣獎勵", () => {
  const empty = (env: KartEnv) => launch(env, 60);
  const gated = driftReward({ gaugeRewardContext: true, straightDriftPenalty: 1 }, empty);
  const open = driftReward({ gaugeRewardContext: false }, empty);
  assert.ok(Math.abs(gated.total - open.total) < 1e-6, "no gating, no penalty");
});

test("集氣情境：直線上正在噴、但手上沒有存氣時，斷位照樣給集氣獎勵", () => {
  const runningNoStock = (env: KartEnv) => {
    launch(env, 60);
    env.kart.runtime.speedSlots[0] = 6;
    env.step({ ...THROTTLE, boost: 1 });
    assert.equal(env.kart.runtime.physicsState, 3, "nitro running");
    assert.deepEqual(env.kart.runtime.speedSlots, [-1, -1], "none in stock");
  };
  const gated = driftReward({ gaugeRewardContext: true, straightDriftPenalty: 1 }, runningNoStock);
  const open = driftReward({ gaugeRewardContext: false }, runningNoStock);
  assert.ok(gated.env.kart.runtime.pendingGauge > 0);
  assert.ok(Math.abs(gated.total - open.total) < 1e-6, "no gating, no penalty");
});

test("集氣情境：彎道裡噴著氮氣甩尾，照樣給集氣獎勵", () => {
  const inCorner = (env: KartEnv) => {
    env.reset({ official: false });
    assert.ok(cornerAt(env.corners, lapDistance(env.corners, env.world.getRouteState(env.kart)), 10) >= 0);
    env.step({ ...THROTTLE, boost: 1 });
    assert.equal(env.kart.runtime.physicsState, 3, "nitro running");
  };
  const config = { cornerStartProbability: 1, cornerLeadMeters: 5, practiceSpeedKmh: 120, practiceNitros: 1 };
  const gated = driftReward({ ...config, gaugeRewardContext: true, straightDriftPenalty: 1 }, inCorner);
  const open = driftReward({ ...config, gaugeRewardContext: false }, inCorner);
  assert.ok(gated.env.kart.runtime.pendingGauge > 0);
  assert.ok(Math.abs(gated.total - open.total) < 1e-6, `corner pays the same: ${gated.total} vs ${open.total}`);
});

test("集氣獎勵：只算甩尾集氣，1587 的速度集氣不給（避免為了集氣不開氮氣）", () => {
  const env = new KartEnv(track, { gaugeReward: 100, gaugeRewardLive: true, wallPenalty: 0, nitroReward: 0 });
  launch(env, 150);                                   // > 120 km/h, no boost, no drift: speed charge
  const before = env.kart.runtime.committedGauge;
  let total = 0, progress = 0;
  for (let i = 0; i < 30; i++) { const r = env.step(THROTTLE); total += r.reward; progress = r.info.progress; }
  assert.ok(env.kart.runtime.committedGauge > before, "speed charge happened");
  void progress;
  // Reward is progress only: at most ~60 m/s × 0.96 s.
  assert.ok(total < 60, `no gauge reward from speed charge: ${total}`);
});
