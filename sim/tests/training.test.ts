/**
 * Training optimisation (2026-11-30): wall ending, start drill and start
 * rewards, drift quality counters and costs, nitro-cancel penalty.
 * Run from kartai/: `npm test`.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { loadTrack } from "../load-track.ts";
import { KartEnv, FIRST_GAUGE_HORIZON_S } from "../env.ts";
import { scriptedAction } from "../scripted-driver.ts";
import type { KartAction } from "../input-bridge.ts";

const track = await loadTrack("village_I04");
const THROTTLE: KartAction = { steer: 0, throttle: 1, drift: 0, boost: 0 };

/** Official start with a start boost, then `ticks` steps of throttle. */
function launch(env: KartEnv, ticks: number, options: { drill?: boolean } = {}) {
  env.reset({ official: true, ...options });
  let r;
  while (env.msToGo > 0) r = env.step({ ...THROTTLE, throttle: env.msToGo <= 100 ? 1 : 0 });
  for (let i = 0; i < ticks; i++) r = env.step(THROTTLE);
  return r!;
}

/** Drive straight into the wall at the first corner; returns the episode end. */
function driveIntoWall(env: KartEnv) {
  env.reset({ official: true });
  let r;
  do r = env.step(env.msToGo > 0 ? { ...THROTTLE, throttle: env.msToGo <= 100 ? 1 : 0 } : THROTTLE);
  while (!r.terminated && !r.truncated && r.info.raceTimeMs < 30_000);
  return r;
}

test("撞牆結束：一步掉速 ≥ 門檻就結束這一局，關閉時照常跑", () => {
  const ended = driveIntoWall(new KartEnv(track, { wallEndSpeedLossKmh: 15 }));
  assert.equal(ended.info.endReason, "wall");
  const off = driveIntoWall(new KartEnv(track));
  assert.notEqual(off.info.endReason, "wall");
});

test("撞牆結束：輕擦（掉速很少）不會結束", () => {
  // An impossible threshold: hits happen but none loses that much.
  const r = driveIntoWall(new KartEnv(track, { wallEndSpeedLossKmh: 500 }));
  assert.notEqual(r.info.endReason, "wall");
});

test("撞牆結束：規則型司機第一次重撞（約 22 秒，掉 38 km/h）就結束；正式計時設定不會", () => {
  const run = (wallEndSpeedLossKmh: number) => {
    const env = new KartEnv(track, { wallEndSpeedLossKmh });
    env.reset({ official: true });
    let r;
    do r = env.step(scriptedAction(env));
    while (!r.terminated && !r.truncated);
    return r;
  };
  const ended = run(15);
  assert.equal(ended.info.endReason, "wall");
  assert.ok(ended.info.raceTimeMs > 20_000 && ended.info.raceTimeMs < 24_000, `${ended.info.raceTimeMs}`);
  assert.equal(run(0).info.endReason, "finished");
});

test("起步訓練場：從正式起點出發、GO 後 12 秒結束，不算正式比賽", () => {
  const env = new KartEnv(track, { startDrillSeconds: 12 });
  env.reset({ drill: true });
  assert.ok(env.isStartDrill);
  assert.equal(env.isOfficialRun, false);
  assert.ok(env.msToGo > 0, "要先倒數");
  let r;
  do r = env.step(env.msToGo > 0 ? { ...THROTTLE, throttle: env.msToGo <= 100 ? 1 : 0 } : THROTTLE);
  while (!r.terminated && !r.truncated);
  assert.equal(r.info.endReason, "drill-end");
  assert.ok(r.truncated);
  assert.ok(Math.abs(r.info.raceTimeMs - 12_000) <= 32);
  assert.ok(r.info.skill!.startProgress > 100, `12 秒跑了 ${r.info.skill!.startProgress} m`);
  assert.equal(r.info.skill!.startBoost, 1);
});

test("起步訓練場：機率抽到時是起步局，正式計時（official: true）永遠不是", () => {
  const env = new KartEnv(track, { startDrillProbability: 1 });
  env.reset();
  assert.ok(env.isStartDrill);
  env.reset({ official: true });
  assert.equal(env.isStartDrill, false);
});

test("自動起步：倒數由程式操作、每次都有起步加速，AI 從 GO 接手", () => {
  const env = new KartEnv(track, { scriptedStart: true });
  env.reset({ official: true, recordTrace: true });
  assert.ok(env.msToGo <= 0, "reset 回來時已經 GO");
  assert.equal(env.kart.runtime.physicsState, 1, "起步加速中");
  assert.equal((env as any).skill.startBoost, 1);
  const trace = env.getTrace()!;
  const firstPress = trace.find(f => f.keys[1] === 1)!;
  assert.ok(Math.abs(firstPress.timeMs - 16 - 7000) <= 100, `按下 ↑ 在 ${firstPress.timeMs}`);
  // Practice starts are not affected.
  env.reset({ official: false });
  assert.ok(env.msToGo <= 0);
});

test("終盤：手上的氮氣夠開到終點時，直線甩尾不給集氣獎勵、照直線有氣扣分", () => {
  const env = new KartEnv(track, { endgameNoGauge: true, gaugeReward: 100, gaugeRewardLive: true,
    gaugeRewardContext: true, straightDriftPenalty: 1 });
  env.reset({ official: true });
  const remainingAt = (progress: number) => (env as any).nitroReachesFinish(progress);
  env.kart.runtime.speedSlots[0] = 6; env.kart.runtime.speedSlots[1] = 6;
  const full = track.laps * track.lapLength;
  assert.equal(remainingAt(full - 100), true, "兩格氮氣夠跑最後 100 m");
  assert.equal(remainingAt(full - 3000), false, "不夠跑 3000 m");
  env.kart.runtime.speedSlots[0] = -1; env.kart.runtime.speedSlots[1] = -1;
  assert.equal(remainingAt(full - 100), false, "沒有氮氣就不算終盤");
});

test("第一管獎勵：越早集滿越多，第一次噴氮另外加分", () => {
  const env = new KartEnv(track, { firstGaugeReward: 20, firstNitroReward: 10, wallPenalty: 0 });
  launch(env, 60);
  const t = env.raceTimeMs;
  env.kart.runtime.committedGauge = env.kart.tuning.driftMaxGauge;
  const ref = new KartEnv(track, { wallPenalty: 0 });
  launch(ref, 60);
  ref.kart.runtime.committedGauge = ref.kart.tuning.driftMaxGauge;
  const fill = env.step(THROTTLE), fillRef = ref.step(THROTTLE);
  assert.equal(fill.info.gaugeFills, 1);
  const expected = 20 * Math.max(0, 1 - (t + 32) / 1000 / FIRST_GAUGE_HORIZON_S);
  assert.ok(Math.abs(fill.reward - fillRef.reward - expected) < 1e-6, `${fill.reward - fillRef.reward} vs ${expected}`);
  const fire = env.step({ ...THROTTLE, boost: 1 }), fireRef = ref.step({ ...THROTTLE, boost: 1 });
  assert.equal(fire.info.boostUses, 1);
  const fireExpected = 10 * Math.max(0, 1 - (env as any).skill.firstNitroMs / 1000 / FIRST_GAUGE_HORIZON_S);
  assert.ok(fireExpected > 0 && fireExpected < 10);
  assert.ok(Math.abs(fire.reward - fireRef.reward - fireExpected) < 1e-6);
});

test("甩尾中重按甩尾鍵：計數並扣分", () => {
  const cfg = { driftRepressCost: 1, wallPenalty: 0 };
  const env = new KartEnv(track, cfg);
  launch(env, 40);
  env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });          // start a drift
  for (let i = 0; i < 5; i++) env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  assert.ok(env.kart.state.drifting, "應該在甩尾");
  env.step({ steer: 1, throttle: 1, drift: 0, boost: 0 });          // drift key up…
  const repress = env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });   // …and down again, same side
  const skill = (env as any).skill;
  assert.equal(skill.driftRepresses, 1);
  // The same step without the cost.
  const ref = new KartEnv(track, { wallPenalty: 0 });
  launch(ref, 40);
  ref.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  for (let i = 0; i < 5; i++) ref.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  ref.step({ steer: 1, throttle: 1, drift: 0, boost: 0 });
  const refStep = ref.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  assert.ok(Math.abs(refStep.reward - repress.reward - 1) < 1e-6);
});

test("反胎：放開甩尾後馬上反方向再按，算反胎不算重按", () => {
  const env = new KartEnv(track);
  launch(env, 40);
  for (let i = 0; i < 8; i++) env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  env.step({ steer: 2, throttle: 1, drift: 0, boost: 0 });
  env.step({ steer: 2, throttle: 1, drift: 1, boost: 0 });
  const skill = (env as any).skill;
  assert.equal(skill.driftEndCounterDrift, 1);
  assert.equal(skill.driftRepresses, 0);
});

test("最佳化：甩尾鍵按著、方向鍵換到反方向收尾", () => {
  const env = new KartEnv(track);
  launch(env, 40);
  for (let i = 0; i < 8; i++) env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  env.step({ steer: 2, throttle: 1, drift: 1, boost: 0 });
  assert.equal((env as any).skill.driftEndCounterSteer, 1);
});

test("胎痕寬度：甩尾中的 cos(側滑角) 平均在 0–1 之間，有甩尾就有紀錄", () => {
  const env = new KartEnv(track);
  launch(env, 40);
  for (let i = 0; i < 15; i++) env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  const s = (env as any).skill;
  assert.ok(s.drifts >= 1 && s.driftTicks > 5);
  const width = s.driftWidthSum / s.driftTicks;
  assert.ok(width > 0 && width <= 1, `寬度 ${width}`);
});

test("胎痕寬度獎勵只在彎道內甩尾時給；甩尾成本每次開始甩尾都扣", () => {
  const env = new KartEnv(track, { driftStartCost: 0.5, wallPenalty: 0 });
  const ref = new KartEnv(track, { wallPenalty: 0 });
  launch(env, 40); launch(ref, 40);
  const a = env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  const b = ref.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  assert.equal(a.info.driftStarts, 1);
  assert.ok(Math.abs(b.reward - a.reward - 0.5) < 1e-6);
});

test("噴射中放開 ↑：每次扣分", () => {
  const env = new KartEnv(track, { nitroCancelPenalty: 5, wallPenalty: 0 });
  const ref = new KartEnv(track, { wallPenalty: 0 });
  for (const e of [env, ref]) {
    launch(e, 60);
    e.kart.runtime.committedGauge = e.kart.tuning.driftMaxGauge;
    e.step(THROTTLE);
    e.step({ ...THROTTLE, boost: 1 });
    e.step(THROTTLE);
  }
  const a = env.step({ ...THROTTLE, throttle: 0 });
  const b = ref.step({ ...THROTTLE, throttle: 0 });
  assert.equal((env as any).skill.nitroCancels, 1);
  assert.ok(Math.abs(b.reward - a.reward - 5) < 1e-6);
});

test("反胎：先放方向鍵、再反方向按甩尾，也算反胎、不扣重按分；同方向重按才扣", () => {
  const env = new KartEnv(track, { driftRepressCost: 1 });
  launch(env, 40);
  for (let i = 0; i < 8; i++) env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  env.step({ steer: 0, throttle: 1, drift: 1, boost: 0 });          // arrow up first: the drift ends
  env.step({ steer: 2, throttle: 1, drift: 0, boost: 0 });          // then the drift key
  assert.ok(env.kart.state.drifting, "還在甩尾的餘勢中");
  env.step({ steer: 2, throttle: 1, drift: 1, boost: 0 });          // opposite side, drift again
  const s = (env as any).skill;
  assert.equal(s.driftRepresses, 0);
  assert.equal(s.driftEndCounterDrift, 1);
  assert.equal(s.driftEndRelease, 0);
});

test("直線規則看兩格：只有一格存氣時直線斷位照給集氣獎勵、不扣分", () => {
  const one = new KartEnv(track, { straightRuleBothSlots: true });
  launch(one, 30);
  one.kart.runtime.speedSlots[0] = 6;
  assert.equal((one as any).driveContext(one.world.getRouteState(one.kart)), "straight-empty");
  one.kart.runtime.speedSlots[1] = 6;
  assert.equal((one as any).driveContext(one.world.getRouteState(one.kart)), "straight-nitro");
  const old = new KartEnv(track);
  launch(old, 30);
  old.kart.runtime.speedSlots[0] = 6;
  assert.equal((old as any).driveContext(old.world.getRouteState(old.kart)), "straight-nitro");
});
