/**
 * Gauge → nitro, nitro use, the transform animation, and the real kart settings.
 * Run from kartai/: `npm test`.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { loadTrack } from "../load-track.ts";
import { KartEnv } from "../env.ts";
import { DEFAULT_KART, DEFAULT_KART_ID, resolveKartConfig } from "../kart.ts";
import { TransformAnimation } from "../transform-animation.ts";
import type { KartAction } from "../input-bridge.ts";

const track = await loadTrack("village_I04");
const THROTTLE: KartAction = { steer: 0, throttle: 1, drift: 0, boost: 0 };

/** Start with a start boost and drive straight for `ticks` steps. */
function launch(env: KartEnv, ticks: number) {
  env.reset({ official: true });
  while (env.msToGo > 0) env.step({ ...THROTTLE, throttle: env.msToGo <= 100 ? 1 : 0 });
  for (let i = 0; i < ticks; i++) env.step(THROTTLE);
}

test("車子設定：預設 1587 疾影 迅，引擎等級與變形設定來自遊戲資源", async () => {
  assert.equal(DEFAULT_KART_ID, 1587);
  assert.equal(DEFAULT_KART.kartId, 1587);
  assert.equal(DEFAULT_KART.engineGrade, 9);
  assert.equal(DEFAULT_KART.visual.transformTime, 700);
  assert.equal(DEFAULT_KART.visual.autoChargeLowSpeed, 120);
  const k373 = await resolveKartConfig(373);
  assert.equal(k373.engineGrade, 5);
  assert.equal(k373.visual.transformTime, 100);
  assert.equal(k373.visual.autoChargeLowSpeed, 999999);
  assert.equal(k373.visual.wheelPosition, Math.fround(0.8));
});

test("集氣：集滿一管會變成一格氮氣，並回報 gaugeFills", () => {
  const env = new KartEnv(track);
  launch(env, 20);
  const runtime = env.kart.runtime;
  assert.deepEqual(runtime.speedSlots, [-1, -1]);
  runtime.committedGauge = env.kart.tuning.driftMaxGauge;
  const r = env.step(THROTTLE);
  assert.equal(r.info.gaugeFills, 1);
  assert.deepEqual(runtime.speedSlots, [6, -1]);
  assert.ok(runtime.committedGauge < env.kart.tuning.driftMaxGauge);
});

test("集氣獎勵：集滿轉成氮氣的那一步，仍然算到最後一段集氣", () => {
  const env = new KartEnv(track, { gaugeReward: 100, wallPenalty: 0 });
  launch(env, 20);
  const runtime = env.kart.runtime;
  const before = runtime.committedGauge;
  runtime.committedGauge = env.kart.tuning.driftMaxGauge;   // the rest of the gauge arrives this step
  const r = env.step(THROTTLE);
  const expectedGauge = 100 * (env.kart.tuning.driftMaxGauge - before) / env.kart.tuning.driftMaxGauge;
  assert.ok(r.reward >= expectedGauge, `reward ${r.reward} < gauge part ${expectedGauge}`);
});

test("氮氣：起步加速期間按不了（遊戲規則）", () => {
  const env = new KartEnv(track);
  launch(env, 10);
  assert.equal(env.kart.runtime.physicsState, 1, "還在起步加速");
  env.kart.runtime.committedGauge = env.kart.tuning.driftMaxGauge;
  env.step(THROTTLE);
  assert.equal(env.step({ ...THROTTLE, boost: 1 }).info.boostUses, 0);
  assert.deepEqual(env.kart.runtime.speedSlots, [6, -1], "氮氣還留著");
});

test("氮氣：按下用掉一格、進入噴射狀態，比不噴快", () => {
  const boosted = new KartEnv(track);
  launch(boosted, 60);                                   // after the 1.4 s start boost
  assert.equal(boosted.kart.runtime.physicsState, 0);
  boosted.kart.runtime.committedGauge = boosted.kart.tuning.driftMaxGauge;
  boosted.step(THROTTLE);
  const use = boosted.step({ ...THROTTLE, boost: 1 });
  assert.equal(use.info.boostUses, 1);
  assert.equal(boosted.kart.runtime.physicsState, 3);
  assert.deepEqual(boosted.kart.runtime.speedSlots, [-1, -1]);
  let r = use;
  for (let i = 0; i < 40; i++) r = boosted.step(THROTTLE);

  const plain = new KartEnv(track);
  launch(plain, 60);
  let q;
  for (let i = 0; i < 42; i++) q = plain.step(THROTTLE);
  assert.ok(r.info.progress > q!.info.progress + 5, `boost ${r.info.progress} vs plain ${q!.info.progress}`);
});

test("變形：1587 時速超過 120 km/h 後約 0.7 秒進入變形狀態", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  while (env.msToGo > 0) env.step({ ...THROTTLE, throttle: env.msToGo <= 100 ? 1 : 0 });
  let over120At = -1, transformedAt = -1;
  for (let i = 0; i < 120 && transformedAt < 0; i++) {
    const r = env.step(THROTTLE);
    if (over120At < 0 && r.info.speedKmh > 120) over120At = r.info.raceTimeMs;
    if (TransformAnimation.isTransformed(env.kart.runtime.animationSlot)) transformedAt = r.info.raceTimeMs;
  }
  assert.ok(over120At > 0 && transformedAt > 0);
  const delay = transformedAt - over120At;
  assert.ok(delay >= 700 - 64 && delay <= 700 + 96, `變形花了 ${delay} ms`);
});

test("變形：只在噴射時變形的 373，噴射時變形、結束後變回來", async () => {
  const env = new KartEnv(track, { kart: await resolveKartConfig(373) });
  launch(env, 40);
  assert.equal(env.kart.runtime.animationSlot, 0, "沒噴射時不變形（autoChargeLowSpeed 999999）");
  env.kart.runtime.committedGauge = env.kart.tuning.driftMaxGauge;
  env.step(THROTTLE);
  env.step({ ...THROTTLE, boost: 1 });
  for (let i = 0; i < 6; i++) env.step(THROTTLE);
  assert.ok(TransformAnimation.isTransformed(env.kart.runtime.animationSlot), "噴射 0.1 秒後應該已變形");
  for (let i = 0; i < 140; i++) env.step(THROTTLE);  // 3.2 s nitro ends
  assert.equal(env.kart.runtime.physicsState, 0);
  assert.ok(!TransformAnimation.isTransformed(env.kart.runtime.animationSlot), "噴射結束後應該變回來");
});

test("變形加速：同樣噴氮氣，有變形比沒變形跑得遠", () => {
  const run = (transform: boolean) => {
    const env = new KartEnv(track);
    if (!transform) (env as any).animation = (env.stepper as any).animation =
      new TransformAnimation(env.config.kart.visual, false);
    launch(env, 60);
    env.kart.runtime.committedGauge = env.kart.tuning.driftMaxGauge;
    env.step(THROTTLE);
    env.step({ ...THROTTLE, boost: 1 });
    let r;
    for (let i = 0; i < 60; i++) r = env.step(THROTTLE);
    return r!.info.progress;
  };
  const withTransform = run(true), without = run(false);
  assert.ok(withTransform > without + 2, `變形 ${withTransform.toFixed(1)} m vs 不變形 ${without.toFixed(1)} m`);
});
