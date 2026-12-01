/**
 * M1 checks for the headless environment. Run from kartai/: `npm test`.
 */
import assert from "node:assert/strict";
import test from "node:test";
import { loadTrack } from "../load-track.ts";
import { KartEnv, OBS_SIZE, COUNTDOWN_MS } from "../env.ts";
import { scriptedAction } from "../scripted-driver.ts";
import type { KartAction } from "../input-bridge.ts";

const TRACK_ID = "village_I04";
const track = await loadTrack(TRACK_ID);
const THROTTLE: KartAction = { steer: 0, throttle: 1, drift: 0, boost: 0 };
const IDLE: KartAction = { steer: 0, throttle: 0, drift: 0, boost: 0 };

/** Wait out the countdown of an official race with no keys held. */
function skipCountdown(env: KartEnv): void {
  while (env.msToGo > 0) env.step(IDLE);
}

function positionsOf(env: KartEnv, ticks: number): string[] {
  const out: string[] = [];
  for (let i = 0; i < ticks; i++) {
    const r = env.step(scriptedAction(env));
    const p = env.kart.body.position;
    out.push(`${p.x},${p.y},${p.z}`);
    if (r.terminated || r.truncated) break;
  }
  return out;
}

test("賽道載入：運河 3 圈、可無畫面訓練", () => {
  assert.equal(track.trackId, TRACK_ID);
  assert.equal(track.laps, 3);
  assert.equal(track.sections.length, 25);
  assert.ok(Math.abs(track.lapLength - 1667) < 1);
});

test("決定性：兩個環境、同樣的輸入，每一步位置完全相同", () => {
  const a = new KartEnv(track); a.reset({ official: true });
  const b = new KartEnv(track); b.reset({ official: true });
  assert.deepEqual(positionsOf(a, 600), positionsOf(b, 600));
});

test("決定性：同一個環境 reset 後重跑，結果與第一次相同", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  const first = positionsOf(env, 600);
  env.reset({ official: true });
  assert.deepEqual(positionsOf(env, 600), first);
});

test("時間切片：每步 32 ms = 16 個 2 ms 物理子步", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  const slices: number[] = [];
  const original = env.kart.stepSubstep.bind(env.kart);
  env.kart.stepSubstep = (seconds: number, ...rest: unknown[]) => {
    slices.push(seconds);
    return original(seconds, ...rest);
  };
  for (let i = 0; i < 10; i++) {
    slices.length = 0;
    env.step(THROTTLE);
    assert.equal(slices.length, 16);
    for (const s of slices) assert.equal(s, Math.fround(0.002));
  }
});

test("規則型司機從正式起點跑完全部圈數", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  let total = 0;
  let last;
  for (;;) {
    last = env.step(scriptedAction(env));
    total += last.reward;
    if (last.terminated || last.truncated) break;
  }
  assert.equal(last.info.endReason, "finished");
  assert.ok(last.info.finishTimeMs! > 60_000 && last.info.finishTimeMs! < 200_000);
  // Progress covers all laps; total reward is progress minus wall penalties.
  const expected = track.lapLength * track.laps;
  assert.ok(Math.abs(last.info.progress - expected) / expected < 0.01,
    `progress ${last.info.progress} vs ${expected}`);
  assert.ok(total <= last.info.progress + 1e-6);
});

test("獎勵：前進為正，倒車為負，撞牆的那一步扣 wallPenalty", () => {
  const env = new KartEnv(track, { wallPenalty: 0.4 });
  env.reset({ official: true });
  skipCountdown(env);
  let forward = 0;
  for (let i = 0; i < 60; i++) forward += env.step(THROTTLE).reward;
  assert.ok(forward > 10, `forward reward ${forward}`);

  env.reset({ official: true });
  skipCountdown(env);
  let backward = 0;
  for (let i = 0; i < 90; i++) backward += env.step({ steer: 0, throttle: 2, drift: 0, boost: 0 }).reward;
  assert.ok(backward < 0, `reverse reward ${backward}`);

  // Straight into the first corner wall: each step's reward = Δprogress − 0.4 if it hit.
  env.reset({ official: true });
  skipCountdown(env);
  let previous = 0;
  let sawHit = false;
  for (let i = 0; i < 400; i++) {
    const r = env.step(THROTTLE);
    const expected = r.info.progress - previous - (r.info.wallHit ? 0.4 : 0);
    assert.ok(Math.abs(r.reward - expected) < 1e-9);
    previous = r.info.progress;
    sawHit ||= r.info.wallHit;
    if (r.terminated || r.truncated) break;
  }
  assert.ok(sawHit, "直衝第一個彎應該會撞牆");
});

test("結束條件：不踩油門會因為卡住而結束", () => {
  const env = new KartEnv(track, { stuckSeconds: 3 });
  env.reset({ official: true });
  let r;
  do r = env.step({ steer: 0, throttle: 0, drift: 0, boost: 0 });
  while (!r.terminated && !r.truncated);
  assert.equal(r.info.endReason, "stuck");
  assert.ok(r.info.raceTimeMs <= 3200);
});

test("中途起步：從 0 開始計算前進，往前開會增加", () => {
  const env = new KartEnv(track, { seed: 7 });
  for (let n = 0; n < 5; n++) {
    const obs = env.reset({ official: false });
    assert.equal(env.isOfficialRun, false);
    assert.equal(obs.length, OBS_SIZE);
    let progress = 0;
    for (let i = 0; i < 120; i++) {
      const r = env.step(scriptedAction(env));
      progress = r.info.progress;
      if (r.terminated || r.truncated) break;
    }
    assert.ok(progress > 20, `mid-track start ${n}: progress ${progress}`);
  }
});

test("觀測值：長度固定、沒有 NaN，數值大致在 [-1, 1]", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  for (let i = 0; i < 800; i++) {
    const r = env.step(scriptedAction(env));
    assert.equal(r.observation.length, OBS_SIZE);
    for (const v of r.observation) {
      assert.ok(Number.isFinite(v));
      assert.ok(Math.abs(v) <= 1.5, `obs value ${v}`);
    }
    if (r.terminated || r.truncated) break;
  }
});

/** Accelerate, drift left for 20 steps, release, then lift and press forward once the mini-boost window opens. */
function driftThenMiniBoost(env: KartEnv) {
  const results = [];
  for (let i = 0; i < 90; i++) env.step(THROTTLE);
  for (let i = 0; i < 20; i++) env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  let phase: "wait" | "lift" | "pressed" = "wait";
  for (let i = 0; i < 60; i++) {
    let throttle = 1;
    if (phase === "wait" && env.kart.runtime.driftLifecycleB50 > 0) { phase = "lift"; throttle = 0; }
    else if (phase === "lift") phase = "pressed";
    results.push(env.step({ steer: 0, throttle, drift: 0, boost: 0 }));
  }
  return results;
}

test("小噴：漂移後回穩、放開再按油門會觸發一次，並加上 miniBoostReward", () => {
  const env = new KartEnv(track, { miniBoostReward: 10 });
  env.reset({ official: true });
  const results = driftThenMiniBoost(env);
  const fired = results.filter(r => r.info.miniBoosts > 0);
  assert.equal(fired.length, 1, "一次漂移只應觸發一次小噴");
  const r = fired[0]!;
  assert.equal(r.info.miniBoosts, 1);
  assert.equal(env.kart.runtime.driftLifecycleB50, 0, "觸發後引擎會關閉窗口");
  // reward = progress gained this step + 10 for the mini boost (no wall here).
  const index = results.indexOf(r);
  const before = index > 0 ? results[index - 1]!.info.progress : r.info.progress;
  assert.ok(!r.info.wallHit);
  assert.ok(Math.abs(r.reward - (r.info.progress - before) - 10) < 1e-9);
});

test("小噴：miniBoostReward = 0 時仍會觸發，但不加分", () => {
  const env = new KartEnv(track, { miniBoostReward: 0 });
  env.reset({ official: true });
  const results = driftThenMiniBoost(env);
  let previous = results[0]!.info.progress - results[0]!.reward;
  for (const r of results) {
    if (!r.info.wallHit) assert.ok(Math.abs(r.reward - (r.info.progress - previous)) < 1e-9);
    previous = r.info.progress;
  }
  assert.equal(results.reduce((n, r) => n + r.info.miniBoosts, 0), 1);
});

test("小噴：miniBoostNoStockOnly 時手上有氣不給小噴獎勵，沒氣照給", () => {
  const run = (stock: boolean) => {
    const env = new KartEnv(track, { miniBoostReward: 10, miniBoostNoStockOnly: true });
    env.reset({ official: true });
    if (stock) env.kart.runtime.speedSlots[0] = 6;
    const results = driftThenMiniBoost(env);
    const index = results.findIndex(r => r.info.miniBoosts > 0);
    assert.ok(index > 0, "要觸發小噴");
    const r = results[index]!;
    assert.ok(!r.info.wallHit);
    return r.reward - (r.info.progress - results[index - 1]!.info.progress);
  };
  assert.ok(Math.abs(run(true)) < 1e-9, "有氣：不加分");
  assert.ok(Math.abs(run(false) - 10) < 1e-9, "沒氣：加 10");
});

test("小噴：miniBoostNoNitro 時，放開 ↑ 中斷氮氣做出的小噴不給獎勵；沒噴氮氣時照給", () => {
  const run = (nitro: boolean) => {
    const env = new KartEnv(track, { miniBoostReward: 10, miniBoostNoStockOnly: true, miniBoostNoNitro: true });
    env.reset({ official: true });
    const results = [];
    for (let i = 0; i < 90; i++) results.push(env.step(THROTTLE));
    if (nitro) {
      env.kart.runtime.speedSlots[0] = 6;
      results.push(env.step({ ...THROTTLE, boost: 1 }));
      assert.ok([3, 4, 10].includes(env.kart.runtime.physicsState), "nitro running");
    }
    for (let i = 0; i < 20; i++) results.push(env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 }));
    let phase: "wait" | "lift" | "pressed" = "wait";
    for (let i = 0; i < 60; i++) {
      let throttle = 1;
      if (phase === "wait" && env.kart.runtime.driftLifecycleB50 > 0) { phase = "lift"; throttle = 0; }
      else if (phase === "lift") phase = "pressed";
      results.push(env.step({ steer: 0, throttle, drift: 0, boost: 0 }));
    }
    const index = results.findIndex(r => r.info.miniBoosts > 0);
    assert.ok(index > 0, "要觸發小噴");
    const r = results[index]!;
    assert.ok(!r.info.wallHit);
    return { bonus: r.reward - (r.info.progress - results[index - 1]!.info.progress), cancels: (env as any).skill.nitroCancels };
  };
  const plain = run(false);
  assert.ok(Math.abs(plain.bonus - 10) < 1e-9, `沒噴氮氣：+10，實際 ${plain.bonus}`);
  const fromNitro = run(true);
  assert.ok(Math.abs(fromNitro.bonus) < 1e-9, `噴氮氣中：不加分，實際 ${fromNitro.bonus}（取消 ${fromNitro.cancels} 次）`);
});

test("輸入：同時按方向和漂移會觸發 drift-start，再按油門送出 forward-down", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  for (let i = 0; i < 60; i++) env.step(THROTTLE);
  env.step({ steer: 1, throttle: 1, drift: 1, boost: 0 });
  assert.ok(env.input.commandLog.includes("drift-start"));
  env.step({ steer: 0, throttle: 0, drift: 0, boost: 0 });
  assert.ok(env.input.commandLog.includes("forward-up"));
  env.step(THROTTLE);
  assert.ok(env.input.commandLog.includes("forward-down"));
});

test("倒數：正式起點先倒數 7 秒，車子鎖住不動，期間不會結束", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  assert.ok(env.msToGo > 0 && env.msToGo <= 1504, "AI 在 GO 前約 1.5 秒接手");
  const start = { ...env.kart.body.position };
  // Every step that ends before GO (the next one crosses it and starts the race).
  while (env.msToGo > 32) {
    const r = env.step(THROTTLE);                 // holding forward does nothing while locked
    assert.equal(r.terminated || r.truncated, false);
    assert.ok(r.info.raceTimeMs <= 0);
  }
  const p = env.kart.body.position;
  assert.ok(Math.hypot(p.x - start.x, p.z - start.z) < 0.05, "倒數期間車子不應該移動");
  const mid = new KartEnv(track);
  mid.reset({ official: false });
  assert.ok(mid.msToGo <= 0, "中途起步沒有倒數");
});

function runToDistance(env: KartEnv, pressWhenMsToGo: number, meters: number) {
  env.reset({ official: true });
  let boosts = 0, r;
  do {
    r = env.step({ steer: 0, throttle: env.msToGo <= pressWhenMsToGo ? 1 : 0, drift: 0, boost: 0 });
    boosts += r.info.startBoosts;
  } while (r.info.progress < meters && !r.terminated && !r.truncated);
  return { boosts, raceTimeMs: r.info.raceTimeMs, physicsState: env.kart.runtime.physicsState };
}

test("起步加速：GO 前後 100 ms 內按油門才會觸發，而且明顯比較快", () => {
  const env = new KartEnv(track);
  const onTime = runToDistance(env, 100, 150);   // keys land on the step's first 16 ms frame
  const early = runToDistance(env, 320, 150);
  const late = runToDistance(env, -280, 150);
  const held = runToDistance(env, 99_999, 150);
  assert.equal(onTime.boosts, 1);
  assert.equal(early.boosts, 0);
  assert.equal(late.boosts, 0);
  assert.equal(held.boosts, 0, "整個倒數都按住，窗口內沒有按下或放開，不會觸發");
  assert.ok(onTime.raceTimeMs + 800 < early.raceTimeMs, `${onTime.raceTimeMs} vs ${early.raceTimeMs}`);
});

test("起步加速：窗口內放開油門也會觸發（遊戲的規則）", () => {
  const env = new KartEnv(track);
  env.reset({ official: true });
  let boosts = 0;
  while (env.msToGo > -500) {
    const release = env.msToGo <= 100;           // hold through the countdown, release at GO
    boosts += env.step({ steer: 0, throttle: release ? 0 : 1, drift: 0, boost: 0 }).info.startBoosts;
  }
  assert.equal(boosts, 1);
  assert.ok(COUNTDOWN_MS === 7000);
});
