/**
 * Training optimisation (2026-11-30): wall ending, start drill and start
 * rewards, drift quality counters and costs, nitro-cancel penalty.
 * Run from kartai/: `npm test`.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { loadTrack } from "../load-track.ts";
import { KartEnv, FIRST_GAUGE_HORIZON_S } from "../env.ts";
import { resolveKartConfig } from "../kart.ts";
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

test("第一管獎勵的衰減時間可以設定（firstGaugeHorizonS）", () => {
  const horizon = 6;
  const env = new KartEnv(track, { firstGaugeReward: 40, firstGaugeHorizonS: horizon, wallPenalty: 0 });
  launch(env, 60);
  const t = env.raceTimeMs;
  env.kart.runtime.committedGauge = env.kart.tuning.driftMaxGauge;
  const ref = new KartEnv(track, { wallPenalty: 0 });
  launch(ref, 60);
  ref.kart.runtime.committedGauge = ref.kart.tuning.driftMaxGauge;
  const fill = env.step(THROTTLE), fillRef = ref.step(THROTTLE);
  const expected = 40 * Math.max(0, 1 - (t + 32) / 1000 / horizon);
  assert.ok(expected > 0);
  assert.ok(Math.abs(fill.reward - fillRef.reward - expected) < 1e-6, `${fill.reward - fillRef.reward} vs ${expected}`);
});

/** On the start straight: a drift held for `hold` steps, then `after` steps of throttle; total reward. */
function straightDrift(cfg: object, hold: number, after = 30) {
  const env = new KartEnv(track, { wallPenalty: 0, gaugeReward: 30, gaugeRewardLive: true, gaugeRewardContext: true, ...cfg });
  launch(env, 40);
  let total = 0;
  for (let i = 0; i < hold; i++) total += env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 }).reward;
  for (let i = 0; i < after; i++) total += env.step(THROTTLE).reward;
  return { env, total, skill: (env as any).skill };
}

test("甩尾長度看胎痕（state.drifting），不是按鍵：點一下甩尾鍵，胎痕持續更久", () => {
  const { skill } = straightDrift({}, 3);
  assert.equal(skill.drifts, 1);
  assert.equal(skill.slides, 1, "一段胎痕");
  assert.ok(skill.driftTicks > 3, `胎痕 ${skill.driftTicks} 步，按鍵只有 3 步`);
  assert.equal(skill.smallSlides + (skill.straightSlideGauge >= 0.15 ? 1 : 0), 1, "依集氣量分成小甩尾或不是");
  assert.ok(skill.straightSlideGauge > 0);
});

test("直線（沒滿兩格）每開始一次甩尾扣 straightDriftStartCost", () => {
  const cost = straightDrift({ straightDriftStartCost: 3 }, 3), ref = straightDrift({}, 3);
  assert.equal(cost.skill.straightEmptyDriftStarts, 1);
  assert.ok(Math.abs(ref.total - cost.total - 3) < 1e-6, `${ref.total - cost.total}`);
});

test("直線小甩尾：胎痕結束時集氣不到 0.15 管扣 smallSlidePenalty", () => {
  const pen = straightDrift({ smallSlidePenalty: 8 }, 1), ref = straightDrift({}, 1);
  assert.equal(ref.skill.slides, 1);
  const small = ref.skill.smallSlides;
  assert.equal(ref.skill.straightSmallSlides, small, "起跑直線上的小甩尾都算直線小甩尾");
  assert.ok(Math.abs(ref.total - pen.total - 8 * small) < 1e-6, `${ref.total - pen.total} vs ${8 * small}`);
});

test("有氣沒噴：每秒扣 idleNitroPenalty，並計時", () => {
  const env = new KartEnv(track, { wallPenalty: 0, idleNitroPenalty: 10 });
  const ref = new KartEnv(track, { wallPenalty: 0 });
  launch(env, 40); launch(ref, 40);
  env.kart.runtime.speedSlots[0] = 6; ref.kart.runtime.speedSlots[0] = 6;
  const a = env.step(THROTTLE), b = ref.step(THROTTLE);
  assert.ok(Math.abs(b.reward - a.reward - 10 * 0.032) < 1e-6, `${b.reward - a.reward}`);
  assert.equal((env as any).skill.idleNitroTicks, 1);
  assert.equal((env as any).skill.idleNitroFireableTicks, 1);
  env.step({ ...THROTTLE, boost: 1 });
  const c = env.step(THROTTLE);
  assert.equal((env as any).skill.idleNitroTicks, 1, "噴了之後不再計");
  assert.ok(c.reward > 0);
});

test("飛寵 dragon：起步加速 = 規格基準 + 1300，起步更快，回放設定帶著飛寵", async () => {
  const plain = await resolveKartConfig(1587), pet = await resolveKartConfig(1587, 7, "dragon");
  assert.equal(plain.flyingPet, undefined);
  assert.equal(pet.flyingPet!.startForwardAccelItem, 3604);
  assert.ok(Math.abs(pet.flyingPet!.startForwardAccelSpeed - 5255.5557) < 1e-3);
  const dist = (kart: any) => {
    const env = new KartEnv(track, { kart, wallPenalty: 0, scriptedStart: true });
    env.reset({ official: true });
    while (env.raceTimeMs < 1000) env.step(THROTTLE);
    return { d: (env as any).progress, sim: env.replaySimConfig() };
  };
  const a = dist(plain), b = dist(pet);
  assert.ok(b.d > a.d + 5, `飛寵 ${b.d} vs 無寵 ${a.d}`);
  assert.equal(b.sim.flyingPet?.folder, "dragon");
  assert.equal(a.sim.flyingPet, undefined);
});

test("終點指標：衝線時剩幾格氣、最後 500 m 花幾秒", () => {
  const env = new KartEnv(track, { wallPenalty: 0 });
  env.reset({ official: true });
  let r;
  do r = env.step(scriptedAction(env));
  while (!r.terminated && !r.truncated);
  const skill = (env as any).skill;
  if (r.info.endReason === "finished") {
    assert.ok(skill.finishStock >= 0 && skill.finishStock <= 2);
    assert.ok(skill.last500Ms > 3000 && skill.last500Ms < 30000, `${skill.last500Ms}`);
  } else {
    assert.equal(skill.finishStock, -1);
  }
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

test("直線兩格都滿：每秒有胎痕扣 straightMarkPenalty（按秒，不按次數），並計時", () => {
  const run = (straightMarkPenalty: number) => {
    const env = new KartEnv(track, { wallPenalty: 0, straightRuleBothSlots: true, straightMarkPenalty });
    launch(env, 40);
    env.kart.runtime.speedSlots[0] = 6; env.kart.runtime.speedSlots[1] = 6;
    let total = 0;
    for (let i = 0; i < 8; i++) total += env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 }).reward;
    for (let i = 0; i < 20; i++) total += env.step(THROTTLE).reward;
    return { total, skill: (env as any).skill };
  };
  const pen = run(10), ref = run(0);
  const ticks = ref.skill.straightNitroMarkTicks;
  assert.ok(ticks > 8, `胎痕 ${ticks} 步`);
  assert.equal(ref.skill.straightMarkTicks, ticks, "這段直線全在兩格滿的情況");
  assert.ok(Math.abs(ref.total - pen.total - 10 * 0.032 * ticks) < 1e-6, `${ref.total - pen.total}`);
});

test("直線噴射：記錄噴射中有沒有胎痕和不甩時的時速", () => {
  const env = new KartEnv(track, { wallPenalty: 0 });
  launch(env, 60);
  env.kart.runtime.speedSlots[0] = 6;
  env.step({ ...THROTTLE, boost: 1 });
  assert.equal(env.kart.runtime.physicsState, 3, "nitro running");
  for (let i = 0; i < 20; i++) env.step(THROTTLE);
  const s = (env as any).skill;
  assert.ok(s.straightNitroBoostTicks > 10, `${s.straightNitroBoostTicks}`);
  assert.equal(s.straightCleanBoostTicks, s.straightNitroBoostTicks, "沒甩尾");
  assert.ok(s.straightCleanBoostSpeedSum / s.straightCleanBoostTicks > 150);
});

test("直線沒滿兩格：每秒有胎痕扣 straightEmptyMarkPenalty", () => {
  const run = (straightEmptyMarkPenalty: number) => {
    const env = new KartEnv(track, { wallPenalty: 0, straightRuleBothSlots: true, straightEmptyMarkPenalty });
    launch(env, 40);
    let total = 0;
    for (let i = 0; i < 8; i++) total += env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 }).reward;
    for (let i = 0; i < 20; i++) total += env.step(THROTTLE).reward;
    return { total, skill: (env as any).skill };
  };
  const pen = run(3), ref = run(0);
  const ticks = ref.skill.straightMarkTicks - ref.skill.straightNitroMarkTicks;
  assert.ok(ticks > 8, `胎痕 ${ticks} 步`);
  assert.ok(Math.abs(ref.total - pen.total - 3 * 0.032 * ticks) < 1e-6, `${ref.total - pen.total}`);
});

test("直線高速：時速超過門檻時每秒加 straightSpeedReward，並計時", () => {
  const run = (straightSpeedReward: number) => {
    // Threshold low enough that the throttle-only kart passes it on the first straight.
    const env = new KartEnv(track, { wallPenalty: 0, straightSpeedReward, straightFastKmh: 150 });
    launch(env, 60);
    let total = 0;
    for (let i = 0; i < 10; i++) total += env.step(THROTTLE).reward;
    return { total, skill: (env as any).skill };
  };
  const on = run(10), off = run(0);
  const ticks = off.skill.straightFastTicks;
  assert.ok(ticks >= 10, `${ticks}`);
  assert.equal(on.skill.straightFastTicks, ticks);
  // launch() also crosses the threshold before the measured steps; compare the whole episode's count.
  assert.ok(Math.abs(on.total - off.total - 10 * 0.032 * 10) < 1e-6, `${on.total - off.total}`);
});

test("拖飄：彎道內有胎痕、時速超過門檻連續 dragDriftMinS 之後每秒加分；直線不算", () => {
  // A corner start with a drift held through it; thresholds low enough for the practice speed.
  const run = (dragDriftReward: number) => {
    const env = new KartEnv(track, {
      wallPenalty: 0, dragDriftReward, dragDriftKmh: 60, dragDriftMinS: 0.5,
      cornerStartProbability: 1, cornerLeadMeters: 5, practiceSpeedKmh: 150,
    });
    env.reset({ official: false });
    let total = 0;
    for (let i = 0; i < 40; i++) total += env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 }).reward;
    return { total, skill: (env as any).skill };
  };
  const on = run(10), off = run(0);
  assert.ok(off.skill.dragDrifts >= 1, `段數 ${off.skill.dragDrifts}`);
  const ticks = off.skill.dragDriftTicks;
  assert.ok(ticks > 0, `${ticks}`);
  assert.equal(on.skill.dragDriftTicks, ticks);
  assert.ok(Math.abs(on.total - off.total - 10 * 0.032 * ticks) < 1e-6, `${on.total - off.total}`);
  // The first 0.5 s (16 ticks) of each span is not paid.
  assert.ok(ticks <= 40 - 16, `${ticks}`);
});

test("拖飄：途中重按甩尾鍵就重新計時（dragDriftOnePress），關掉時照算", () => {
  const run = (dragDriftOnePress: boolean) => {
    const env = new KartEnv(track, {
      wallPenalty: 0, dragDriftReward: 10, dragDriftKmh: 60, dragDriftMinS: 0.5, dragDriftOnePress,
      cornerStartProbability: 1, cornerLeadMeters: 5, practiceSpeedKmh: 150,
    });
    env.reset({ official: false });
    // Hold the drift, tap the drift key off and on every 8 steps (re-presses while sliding).
    for (let i = 0; i < 40; i++) env.step({ steer: 1, throttle: 1, drift: i % 8 === 7 ? 0 : 1, boost: 0 });
    return (env as any).skill;
  };
  const once = run(true), any = run(false);
  assert.equal(once.dragDriftTicks, 0, "每 8 步重按一次，撐不到 0.5 秒（16 步）");
  assert.ok(once.dragDriftTicks <= any.dragDriftTicks);
});

test("一段胎痕最多按 slidePressLimit 次甩尾，之後每多按一次扣 slideExtraPressPenalty", () => {
  const run = (slideExtraPressPenalty: number) => {
    const env = new KartEnv(track, {
      wallPenalty: 0, slidePressLimit: 2, slideExtraPressPenalty,
      cornerStartProbability: 1, cornerLeadMeters: 5, practiceSpeedKmh: 150,
    });
    env.reset({ official: false });
    let total = 0;
    // 5 presses: drift key on, off, on, off, ...
    for (let i = 0; i < 10; i++) total += env.step({ steer: 1, throttle: 1, drift: i % 2 === 0 ? 1 : 0, boost: 0 }).reward;
    return { total, skill: (env as any).skill, env };
  };
  const pen = run(5), ref = run(0);
  assert.equal(ref.skill.slides, 0, "胎痕沒斷過（段數在胎痕結束時才算）");
  assert.equal(ref.env.kart.state.drifting, true);
  assert.equal(ref.skill.slideExtraPresses, 3, "第 3、4、5 次");
  assert.ok(Math.abs(ref.total - pen.total - 3 * 5) < 1e-6, `${ref.total - pen.total}`);
});

test("反胎（反方向按甩尾）重新計數：連續彎左右交替按不扣分", () => {
  const env = new KartEnv(track, {
    wallPenalty: 0, slidePressLimit: 2, slideExtraPressPenalty: 5,
    cornerStartProbability: 1, cornerLeadMeters: 5, practiceSpeedKmh: 150,
  });
  env.reset({ official: false });
  // Right, then counter-drift left, right, left...: each press flips the direction.
  for (let i = 0; i < 10; i++) {
    const steer = Math.floor(i / 2) % 2 === 0 ? 1 : 2;
    env.step({ steer, throttle: 1, drift: i % 2 === 0 ? 1 : 0, boost: 0 });
  }
  const s = (env as any).skill;
  assert.ok(s.driftEndCounterDrift >= 2, `反胎 ${s.driftEndCounterDrift}`);
  assert.equal(s.slideExtraPresses, 0);
});

test("一段胎痕結束後重新計數：兩段各按 2 次不扣分", () => {
  const env = new KartEnv(track, {
    wallPenalty: 0, slidePressLimit: 2, slideExtraPressPenalty: 5,
    cornerStartProbability: 1, cornerLeadMeters: 5, practiceSpeedKmh: 150,
  });
  env.reset({ official: false });
  const presses = (n: number) => {
    for (let i = 0; i < 2 * n; i++) env.step({ steer: 1, throttle: 1, drift: i % 2 === 0 ? 1 : 0, boost: 0 });
  };
  presses(2);
  // Straighten up until the marks and the drift are gone.
  for (let i = 0; i < 60 && (env.kart.state.drifting === true || env.kart.runtime.activeDrift === true); i++) env.step(THROTTLE);
  assert.notEqual(env.kart.state.drifting, true);
  presses(2);
  assert.equal((env as any).skill.slideExtraPresses, 0);
});

test("拖飄：直線上的胎痕不算", () => {
  const env = new KartEnv(track, { wallPenalty: 0, dragDriftReward: 10, dragDriftKmh: 60 });
  launch(env, 40);
  for (let i = 0; i < 30; i++) env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  assert.equal((env as any).skill.dragDriftTicks, 0);
});

test("氣卡在甩尾：沒在噴、手上沒氣、這顆甩尾已集滿一管時每秒扣 heldGaugePenalty，並計時", () => {
  const run = (heldGaugePenalty: number) => {
    const env = new KartEnv(track, { wallPenalty: 0, heldGaugePenalty });
    launch(env, 60);
    let total = 0;
    for (let i = 0; i < 3; i++) total += env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 }).reward;
    // A drift with a full gauge waiting to commit.
    env.kart.runtime.pendingGauge = env.kart.tuning.driftMaxGauge;
    for (let i = 0; i < 5; i++) total += env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 }).reward;
    return { total, skill: (env as any).skill, env };
  };
  const pen = run(10), ref = run(0);
  const ticks = ref.skill.heldGaugeTicks;
  assert.ok(ticks >= 1, `${ticks}`);
  assert.equal(pen.skill.heldGaugeTicks, ticks);
  assert.ok(Math.abs(ref.total - pen.total - 10 * 0.032 * ticks) < 1e-6, `${ref.total - pen.total}`);
});
