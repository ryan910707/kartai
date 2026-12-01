/**
 * KartEnv: a headless, gym-style environment around KartSim's physics.
 *
 *   reset() → observation
 *   step(action) → { observation, reward, terminated, truncated, info }
 *
 * One step holds the action for `tickMs` of game time (32 ms), run as
 * `tickMs / frameMs` physics frames (2 × 16 ms; each frame is 8 substeps of
 * 2 ms), like the game at 60 fps. Time is supplied by this class, never read
 * from a clock, so a step runs as fast as the CPU allows.
 *
 * The stepping itself (keys → physics → nitro inventory → transform slot) is
 * KartSim/client/src/kartai/replay-core.ts, shared with the in-game true
 * replay so a recorded race re-runs identically in the browser.
 */
import { K } from "./kartsim.ts";
import { createKart, DEFAULT_KART, type KartConfig } from "./kart.ts";
import { InputBridge, NEUTRAL_ACTION, type KartAction } from "./input-bridge.ts";
import { TransformAnimation } from "./transform-animation.ts";
import { RaceStepper, COUNTDOWN_MS, START_BOOST_WINDOW_MS, type ReplaySimConfig, type StepResult as FrameStepResult }
  from "../../KartSim/client/src/kartai/replay-core.ts";
import type { TrackBundle, RouteFrame, Vec3 } from "./load-track.ts";
import { findCorners, lapDistance, cornerAt, nextCorner, type CornerMap } from "./corners.ts";

export interface EnvConfig {
  kart: KartConfig;
  /** Action length (ms). */
  tickMs: number;
  /** Physics frame length (ms); tickMs must be a multiple. 16 = the game at 60 fps; 32 = before 2026-11-30. */
  frameMs: number;
  /** Metres deducted for every step that ends touching a side wall. */
  wallPenalty: number;
  /** Metres awarded per full drift gauge charged (集氣獎勵, 0 = off). */
  gaugeReward: number;
  /** Metres awarded each time a mini boost (小噴) starts (0 = off). */
  miniBoostReward: number;
  /** Metres awarded per second spent in nitro (physicsState 3, 4 or 10). R1 氮氣覆蓋 (0 = off). */
  nitroReward: number;
  /**
   * R2 即時集氣: pay gaugeReward for drift charge as it accumulates
   * (pendingGauge growing), instead of for the committed gauge when the drift
   * ends. Only drift charge counts; the speed charge of some karts does not
   * (it would reward holding nitro back). Off = the old rule (committed gauge
   * increases, any source).
   */
  gaugeRewardLive: boolean;
  /**
   * With gaugeRewardLive: no gauge reward for drifting on a straight while a
   * nitro is in stock: fire it and go straight. With none in stock (even while
   * one is running) drifting on a straight (斷位) pays, to store the next one.
   * In corners (with cornerLeadInMeters lead-in) drift charge always pays.
   */
  gaugeRewardContext: boolean;
  /** Metres deducted per drift started on a straight while a nitro is in stock (0 = off). */
  straightDriftPenalty: number;
  /**
   * "In stock" for the straight rule above means both nitro slots full, not
   * just one: with one in stock a 斷位 on a straight still pays, so the kart
   * can build the next gauge (多甩一顆) and take the next corner with a long
   * drag drift (拖飄). The user's rule, 2026-12-01.
   */
  straightRuleBothSlots: boolean;
  /**
   * Official start: the countdown is driven by a fixed script that presses ↑
   * at the step whose keys land 72 ms before GO, inside the ±100 ms start-boost
   * window, so every race starts with a start boost; the agent takes over at
   * GO. A timing, not a decision: PPO cannot learn from keys it did not
   * choose, and the start boost never came by exploration (E0–F2: 0%).
   */
  scriptedStart: boolean;
  /**
   * Near the finish: when the running nitro plus the nitros in stock already
   * reach the finish line, gauge charge no longer pays and drifting on a
   * straight costs like a full stock (corners still pay: drifting them is faster).
   */
  endgameNoGauge: boolean;
  /** Metres awarded once per corner pass, the first time the kart drifts in it. R5 (0 = off). */
  cornerDriftReward: number;
  /** The engine-grade-9 charger (充能器). Off: not trained for now. */
  charger: boolean;
  /** Pay miniBoostReward only before the first gauge fill (小噴 matters only then). */
  miniBoostFirstGaugeOnly: boolean;
  /**
   * Pay miniBoostReward only with no nitro in stock: with one in hand it should
   * be fired, not traded for a 小噴 (F7 kept nitros to farm 小噴, 2026-12-01).
   */
  miniBoostNoStockOnly: boolean;
  /**
   * No miniBoostReward for a 小噴 made during a nitro or within
   * MINI_BOOST_CANCEL_TICKS of cancelling one (lifting ↑ in a nitro cancels it,
   * and a 小噴 needs ↑ lifted). F11b cancelled 21 nitros a race for +10 − 5.
   */
  miniBoostNoNitro: boolean;
  /**
   * Metres per second of tire marks on a straight where drifting is useless
   * (both slots full, or the endgame: context "straight-nitro"). Per second,
   * not per start: F7 kept one drift going for 93% of the race (0 = off).
   */
  straightMarkPenalty: number;
  /**
   * Metres per second of tire marks on a straight where a 斷位 can pay
   * ("straight-empty"). Small, so a drift that charges well (0.7 gauge × 30 =
   * 21 m) still pays and a long drag that charges little does not (0 = off).
   */
  straightEmptyMarkPenalty: number;
  /**
   * Metres per second above straightFastKmh, anywhere after GO (the name is
   * historical: a drag drift through a corner tops 280 km/h too). A nitro on a
   * straight without drifting passes 280 (the user, 2026-12-01); the F7/F9
   * best races spent about 1 s above it (0 = off).
   */
  straightSpeedReward: number;
  straightFastKmh: number;
  /**
   * 拖飄: metres per second in a corner with tire marks above dragDriftKmh,
   * paid once that has held for dragDriftMinS without a break (a tapped small
   * drift restarts the clock). Corners only, so a straight in a nitro does not
   * turn back into one long drift (0 = off). A drift-key press during the run
   * restarts the clock too (dragDriftOnePress): a drag is stretched with the
   * arrows, and re-pressing drift only loses speed (the user, 2026-12-01).
   */
  dragDriftReward: number;
  dragDriftOnePress: boolean;
  /**
   * Drift-key presses allowed in one slide (tire marks start to end, anywhere):
   * drift in + counter-drift out is at most 2 (a double drift + counter-drift
   * is rare, U-turns only; the user, 2026-12-01). Each press beyond it costs
   * slideExtraPressPenalty metres (0 = off).
   */
  slidePressLimit: number;
  slideExtraPressPenalty: number;
  dragDriftKmh: number;
  dragDriftMinS: number;
  /**
   * Metres per drift started on a straight without a full stock (斷位 territory).
   * A drift must charge enough gauge to pay for itself: with gaugeReward 30 and
   * a cost of 3, a slide that charges under 0.1 gauge loses reward.
   */
  straightDriftStartCost: number;
  /** Metres when a slide that started off a corner ends having charged < SMALL_DRIFT_GAUGE (小甩尾). */
  smallSlidePenalty: number;
  /**
   * Metres per second with a nitro in stock, none running, and the engine able
   * to start one (physicsState 0 or 18; e.g. not in the 0.5 s state-2 window
   * after a big drift, where a nitro press is refused): fire it at once.
   */
  idleNitroPenalty: number;
  /**
   * Metres per second with no nitro running and none in stock while the drift
   * in progress already holds a full gauge (committed + pending ≥ max): the
   * gauge only commits when the drift ends, so end it and fire. No dragDriftReward
   * is paid meanwhile. F14 kept dragging with an empty slot (user, 2026-12-01).
   */
  heldGaugePenalty: number;
  /** End the episode on a wall hit that costs at least this much speed in one step (km/h; 0 = off). Training only. */
  wallEndSpeedLossKmh: number;
  /** Metres deducted each time releasing ↑ cancels a running nitro (0 = off). */
  nitroCancelPenalty: number;
  /** Metres deducted per drift started (0 = off). */
  driftStartCost: number;
  /** Metres deducted per drift-key press while already drifting (0 = off). */
  driftRepressCost: number;
  /** Metres per second while drifting in a corner, × cos(slip angle) = the tire-mark gap (0 = off). */
  driftWidthReward: number;
  /** Probability that a reset is a start drill: the official start, ending startDrillSeconds after GO. */
  startDrillProbability: number;
  startDrillSeconds: number;
  /** Official-start runs (races and drills): metres for the first gauge fill, × max(0, 1 − seconds after GO / firstGaugeHorizonS). */
  firstGaugeReward: number;
  /** …for firing the first nitro, × max(0, 1 − seconds after GO / firstGaugeHorizonS). */
  firstNitroReward: number;
  /** Seconds after GO at which firstGaugeReward and firstNitroReward fall to 0 (default FIRST_GAUGE_HORIZON_S). */
  firstGaugeHorizonS: number;
  /**
   * A corner starts this many metres before its curvature does: good drifts
   * begin 20–60 m early (F2 replay), so a short lead-in missed them (corner
   * rate, corner rewards, straight rule). 10 before 2026-12-01.
   */
  cornerLeadInMeters: number;
  /**
   * The drive context (corner rewards, straight rules: drag drift, small-slide
   * penalty, gauge with both slots full) stays "corner" this many metres past
   * the end of a corner's curvature: a drag drift carries on out of it (the
   * user, 2026-12-01). Corner metrics (drift rate, speed kept) do not use it.
   */
  cornerLeadOutMeters: number;
  /** Practice starts: probability of starting `cornerLeadMeters` before a corner instead of anywhere. */
  cornerStartProbability: number;
  cornerLeadMeters: number;
  /** Practice starts: nitros in stock (0–2) and speed (km/h) at the start. */
  practiceNitros: number;
  practiceSpeedKmh: number;
  /** End the episode when progress over `stuckSeconds` is below `stuckMeters`. */
  stuckSeconds: number;
  stuckMeters: number;
  /** End the episode when the kart falls this far behind its best progress. */
  wrongWayMeters: number;
  /** Probability that reset() uses the official start line. */
  officialStartProbability: number;
  /** Time limits in seconds: a full race from the start, and a mid-track practice run. */
  raceTimeLimit: number;
  practiceTimeLimit: number;
  seed: number;
}

export const DEFAULT_ENV: EnvConfig = {
  kart: DEFAULT_KART,
  tickMs: 32,
  frameMs: 16,
  wallPenalty: 0.4,
  gaugeReward: 0,
  miniBoostReward: 0,
  nitroReward: 0,
  gaugeRewardLive: false,
  gaugeRewardContext: false,
  straightDriftPenalty: 0,
  straightRuleBothSlots: false,
  scriptedStart: false,
  endgameNoGauge: false,
  cornerDriftReward: 0,
  charger: false,
  miniBoostFirstGaugeOnly: false,
  miniBoostNoStockOnly: false,
  miniBoostNoNitro: false,
  straightMarkPenalty: 0,
  straightEmptyMarkPenalty: 0,
  straightSpeedReward: 0,
  straightFastKmh: 280,
  dragDriftReward: 0,
  dragDriftOnePress: true,
  dragDriftKmh: 275,
  dragDriftMinS: 0.5,
  slidePressLimit: 2,
  slideExtraPressPenalty: 0,
  straightDriftStartCost: 0,
  smallSlidePenalty: 0,
  idleNitroPenalty: 0,
  heldGaugePenalty: 0,
  wallEndSpeedLossKmh: 0,
  nitroCancelPenalty: 0,
  driftStartCost: 0,
  driftRepressCost: 0,
  driftWidthReward: 0,
  startDrillProbability: 0,
  startDrillSeconds: 12,
  firstGaugeReward: 0,
  firstNitroReward: 0,
  firstGaugeHorizonS: 12,
  cornerLeadInMeters: 10,
  cornerLeadOutMeters: 0,
  cornerStartProbability: 0,
  cornerLeadMeters: 60,
  practiceNitros: 0,
  practiceSpeedKmh: 0,
  stuckSeconds: 3,
  stuckMeters: 1,
  wrongWayMeters: 30,
  officialStartProbability: 0.25,
  raceTimeLimit: 300,
  practiceTimeLimit: 40,
  seed: 1,
};

/**
 * Route lookahead distances (m) and wall-ray angles (deg).
 *
 * Side convention: KartSim's `body.right` vector points to the kart's LEFT
 * as the player sees it (measured: holding the left key moves the kart
 * toward +body.right). Every "side" value here is projected on body.right,
 * so positive means "toward the left key" and ray angles > 0 look left.
 */
export const LOOKAHEAD_M = [5, 10, 20, 40, 60, 100];
export const RAY_ANGLES_DEG = [-90, -60, -35, -15, 0, 15, 35, 60, 90];
export const RAY_LENGTH_M = 50;
/** Skill block (see observe()): slip, drift, gauge, mini-boost window, boost state, transform, corners. */
const SKILL_OBS = 15;
export const OBS_SIZE = 3 + LOOKAHEAD_M.length * 3 + RAY_ANGLES_DEG.length + 2 + 4 + 2 + 10 + SKILL_OBS;
/** physicsState values that are a nitro: 3 normal, 4 team, 10 dual (二段). */
export const isNitroState = (state: number) => state === 3 || state === 4 || state === 10;
/** A corner counts as drifted when a drift happens from this far before it until its end. */
const CORNER_LEAD_IN_M = 10;   // default of EnvConfig.cornerLeadInMeters
/** firstGaugeReward falls to 0 for a first gauge this many seconds after GO. */
export const FIRST_GAUGE_HORIZON_S = 12;
/** A slide (tire-mark span) that charged less than this many gauges is a small drift (小甩尾). */
/** A 小噴 this many ticks (0.64 s) after a nitro cancel counts as made out of that nitro. */
export const MINI_BOOST_CANCEL_TICKS = 20;
export const SMALL_DRIFT_GAUGE = 0.15;
/** A slide that started off a corner and charged at least this many gauges is a 斷位. */
export const BIG_DRIFT_GAUGE = 0.5;
/** Wall hits in the first second after GO never end an episode. */
const WALL_END_GRACE_MS = 1000;
/** A drift released and re-pressed with the opposite arrow within this long is a counter-drift (反胎). */
const COUNTER_DRIFT_WINDOW_MS = 320;

/** Countdown and start-boost window: see replay-core.ts. GO is at 7000 ms in a .ksv. */
export { COUNTDOWN_MS, START_BOOST_WINDOW_MS } from "../../KartSim/client/src/kartai/replay-core.ts";
/**
 * The agent takes over this long before GO. Inputs earlier in the countdown
 * do nothing useful, so those steps run inside reset() with no keys held
 * (their physics and trace frames are still computed).
 */
export const AGENT_COUNTDOWN_MS = 1504;

export type EndReason = "finished" | "stuck" | "wrong-way" | "fell" | "auto-reset" | "time-limit" | "wall" | "drill-end";

export interface StepInfo {
  tick: number;
  /** Time since GO (negative during the countdown). */
  raceTimeMs: number;
  progress: number;
  lap: number;
  speedKmh: number;
  wallHit: boolean;
  /** Mini boosts (小噴) started this step. */
  miniBoosts: number;
  /** Start boosts (起步加速) started this step (0 or 1). */
  startBoosts: number;
  /** Full drift gauges turned into a nitro this step. */
  gaugeFills: number;
  /** Nitros used this step. */
  boostUses: number;
  /** Drifts started this step. */
  driftStarts: number;
  endReason?: EndReason;
  /** Set on the last step of an episode: skill counters for the whole episode. */
  skill?: SkillStats;
  /** Race time in ms when an official run finishes all laps. */
  finishTimeMs?: number;
}

export interface StepResult {
  observation: Float32Array;
  reward: number;
  terminated: boolean;
  truncated: boolean;
  info: StepInfo;
}

export interface TraceFrame {
  /** Episode timeline: for an official race 0 is the start of the countdown and GO is COUNTDOWN_MS. */
  timeMs: number;
  position: Vec3;
  forward: Vec3;
  right: Vec3;
  up: Vec3;
  /** Body rotation as the game's ghost recorder computes it. */
  rotation: { w: number; x: number; y: number; z: number };
  speedKmh: number;
  drifting: boolean;
  physicsState: number;
  /** Ghost status inputs (see timeattack/ghost-capture.ts). */
  driftVisual: boolean;
  instantAcceleration: boolean;
  progress: number;
  lap: number;
  /** Keys held this step: [steer, throttle, drift, boost] (see input-bridge.ts). */
  keys: [number, number, number, number];
  /** Drift gauge: committed, and charged by the drift in progress (shown together on the dashboard). */
  committedGauge: number;
  pendingGauge: number;
  /** Events of this step, a bit set of TRACE_EVENT values. */
  events: number;
}

/** Skill counters of one episode (after GO). */
export interface SkillStats {
  /** Ticks after GO, and how many of them were in nitro. */
  raceTicks: number;
  nitroTicks: number;
  /** The same, counted only from the first gauge fill (the user's target: nitro all the way after it). */
  ticksAfterFirstFill: number;
  nitroTicksAfterFirstFill: number;
  /** Race time (ms) of the first gauge fill, or -1. */
  firstFillMs: number;
  /** Gauge fills with both nitro slots already full. */
  wastedFills: number;
  /** Corners passed, and how many of them had a drift. */
  cornersPassed: number;
  cornersDrifted: number;
  /** Nitro key presses, and the ones that did not start a nitro although one was in stock. */
  boostPresses: number;
  rejectedBoostPresses: number;
  /** Forward key released during a nitro (that cancels it). */
  nitroCancels: number;
  /** Drifts started in a corner, on a straight with a nitro in stock, on a straight without one (斷位). */
  cornerDriftStarts: number;
  straightNitroDriftStarts: number;
  straightEmptyDriftStarts: number;
  /**
   * Drifts started (drift key + arrow), then slides: tire-mark spans, the game's
   * state.drifting (drift key phase, its decay, and any frame with lateral speed
   * > 1.2 × forward). driftTicks and driftWidthSum (Σ cos slip angle) are over
   * slide ticks.
   */
  drifts: number;
  driftTicks: number;
  driftWidthSum: number;
  /** Drift-key presses while already drifting. */
  driftRepresses: number;
  /** Slides; those that charged < SMALL_DRIFT_GAUGE (小甩尾); off-corner ones that charged ≥ BIG_DRIFT_GAUGE (斷位). */
  slides: number;
  smallSlides: number;
  /** Small slides that started off a corner: the ones smallSlidePenalty charges. */
  straightSmallSlides: number;
  bigStraightSlides: number;
  /** Gauges charged by slides that started off a corner. */
  straightSlideGauge: number;
  /** Ticks after GO with a nitro in stock and none running; of those, ticks when one could have been started. */
  idleNitroTicks: number;
  idleNitroFireableTicks: number;
  /** Official finish: nitros still in stock at the line (-1 = not finished), race time of the last 500 m (-1). */
  finishStock: number;
  last500Ms: number;
  /** 小噴 off corners (斷位 + 小噴). */
  straightMiniBoosts: number;
  /** Ticks after GO with tire marks off a corner; of those, on a "straight-nitro" straight (no reason to drift). */
  straightMarkTicks: number;
  straightNitroMarkTicks: number;
  /** Ticks after GO in a nitro off corners; of those, without tire marks; speed (km/h) summed over the latter. */
  straightNitroBoostTicks: number;
  straightCleanBoostTicks: number;
  straightCleanBoostSpeedSum: number;
  /** Ticks after GO above straightFastKmh (anywhere). */
  straightFastTicks: number;
  /** Ticks after GO with a full gauge held in the drift, no nitro running and none in stock. */
  heldGaugeTicks: number;
  /** Drift-key presses in one slide beyond slidePressLimit. */
  slideExtraPresses: number;
  /** 拖飄 ticks paid by dragDriftReward, and the spans that reached dragDriftMinS. */
  dragDriftTicks: number;
  dragDrifts: number;
  /** How drifts ended: counter-steer (最佳化), counter-drift (反胎), released, wall. */
  driftEndCounterSteer: number;
  driftEndCounterDrift: number;
  driftEndRelease: number;
  driftEndWall: number;
  /** Corner exit speed ÷ entry speed, summed over corners passed. */
  cornerSpeedKeptSum: number;
  /** Official start: a start boost (0/1), race time of the first nitro (-1), progress at startDrillSeconds (-1). */
  startBoost: number;
  firstNitroMs: number;
  startProgress: number;
}

const freshSkill = (): SkillStats => ({
  raceTicks: 0, nitroTicks: 0, ticksAfterFirstFill: 0, nitroTicksAfterFirstFill: 0, firstFillMs: -1,
  wastedFills: 0, cornersPassed: 0, cornersDrifted: 0, boostPresses: 0, rejectedBoostPresses: 0,
  nitroCancels: 0, cornerDriftStarts: 0, straightNitroDriftStarts: 0, straightEmptyDriftStarts: 0,
  drifts: 0, driftTicks: 0, driftWidthSum: 0, driftRepresses: 0, slides: 0, smallSlides: 0,
  straightSmallSlides: 0, bigStraightSlides: 0, straightSlideGauge: 0, idleNitroTicks: 0, idleNitroFireableTicks: 0, finishStock: -1, last500Ms: -1,
  straightMiniBoosts: 0, straightMarkTicks: 0, straightNitroMarkTicks: 0,
  straightNitroBoostTicks: 0, straightCleanBoostTicks: 0, straightCleanBoostSpeedSum: 0, straightFastTicks: 0, dragDriftTicks: 0, dragDrifts: 0, heldGaugeTicks: 0, slideExtraPresses: 0, driftEndCounterSteer: 0,
  driftEndCounterDrift: 0, driftEndRelease: 0, driftEndWall: 0, cornerSpeedKeptSum: 0,
  startBoost: 0, firstNitroMs: -1, startProgress: -1,
});

/** Where the kart is, for gauge rewards: in a corner, or on a straight with or without a nitro in stock. */
export type DriveContext = "corner" | "straight-nitro" | "straight-empty";

/** Bits of TraceFrame.events (also used by the in-game key overlay). */
export const TRACE_EVENT = {
  startBoost: 1,
  miniBoost: 2,
  nitro: 4,
  wallHit: 8,
  driftStart: 16,
  gaugeFull: 32,
} as const;

/** Small deterministic RNG (mulberry32) so runs are reproducible from a seed. */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Corner maps are computed once per track and shared by every env on it. */
const cornerMaps = new WeakMap<TrackBundle, CornerMap>();
function cornerMapFor(track: TrackBundle): CornerMap {
  let map = cornerMaps.get(track);
  // leftSign 1: heading atan2(x, z) grows on a left turn in KartSim's world
  // (checked against the scripted driver's steering on village_I04, sim/probe-route.ts).
  if (!map) cornerMaps.set(track, map = findCorners(track, 1));
  return map;
}

const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;
const sub = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });

/** Clock origin: KartSim treats 0 ms as "not started", so start well above it. */
const CLOCK_ORIGIN_MS = 10_000;

export class KartEnv {
  readonly config: EnvConfig;
  readonly kart: any;
  readonly input: InputBridge;
  /** Runs the frames of each step (shared with the in-game true replay). */
  readonly stepper: RaceStepper;
  private readonly random: () => number;
  private coordinator: any;
  private tick = 0;
  private official = true;
  private progress = 0;
  private bestProgress = 0;
  private startDistance = 0;
  private progressHistory: number[] = [];
  private lastGauge = 0;
  private lastAction: KartAction = NEUTRAL_ACTION;
  private trace: TraceFrame[] | undefined;
  /** The kart model's transform animation, which sets the physics' animation slot. */
  readonly animation: TransformAnimation;
  /** Full gauges converted to nitro in the last advance(). */
  private gaugeFills = 0;
  /** …and whether that fill found both slots full (the nitro is lost). */
  private wastedFill = false;
  /** Animation slot from the transform animation (decides the boost thrust factor). */
  private animationSlot = 0;
  /** How long the current drift has lasted (ms), 0 when not drifting. */
  private driftMs = 0;
  /** Corner segmentation of the track (shared shape, computed per env). */
  readonly corners: CornerMap;
  /** Corner the kart is in (with lead-in), its lap, and whether it drifted there. */
  private cornerIndex = -1;
  private cornerDrifted = false;
  private skill: SkillStats = freshSkill();
  /** pendingGauge after the previous step (drift charge not yet committed). */
  private lastPending = 0;
  /** The current slide (tire-mark span): where it started and the most gauge it has charged. */
  private slide: { context: DriveContext; gauge: number } | undefined;
  private slidePending = 0;
  /** Race time when the kart passed 500 m before the finish (-1 = not yet). */
  private last500AtMs = -1;
  private nitroInStockBefore = false;
  /** This episode is a start drill (see EnvConfig.startDrillProbability). */
  private drill = false;
  /** Drift tracking: direction of the drift in progress (steer 1 left / 2 right), and a release waiting to be classed. */
  private driftSteer = 0;
  /** The last drift end was counted as a release (an arrow let go); a counter-drift may still follow. */
  private lastEndRelease = false;
  private pendingRelease: { atMs: number; steer: number } | undefined;
  private cornerEntrySpeed = 0;
  /** Per-step results the reward needs (set in advance()). */
  private stepNitroCancels = 0;
  /** raceTicks at the last nitro cancel (-1e9 = none). */
  private lastNitroCancelTick = -1e9;
  /** Consecutive ticks in a corner with tire marks above dragDriftKmh. */
  private dragRun = 0;
  private stepRepresses = 0;
  /** The drift key went down this step (any press: new drift, re-press, counter-drift). */
  private stepDriftPress = false;
  /** Drift-key presses in the current slide (reset once the marks and the drift are gone, or by a counter-drift). */
  private slidePresses = 0;
  /** This step's drift press was a counter-drift (反胎): it starts the count again. */
  private stepCounterDrift = false;

  constructor(readonly track: TrackBundle, config: Partial<EnvConfig> = {}) {
    this.config = { ...DEFAULT_ENV, ...config };
    this.random = rng(this.config.seed);
    this.kart = createKart(this.config.kart, { charger: this.config.charger });
    this.corners = cornerMapFor(track);
    this.stepper = new RaceStepper(this.kart, undefined, {
      frameMs: this.config.frameMs, tickMs: this.config.tickMs,
      visual: this.config.kart.visual, laps: track.laps,
    });
    this.stepper.nowMs = CLOCK_ORIGIN_MS;
    this.input = this.stepper.input;
    this.animation = this.stepper.animation;
  }

  /** Episode timeline in ms (see TraceFrame.timeMs). */
  private get clockMs(): number { return this.stepper.clockMs; }
  /** False while an official race is still in its countdown. */
  private get released(): boolean { return this.stepper.released; }

  /** What a replay needs to re-run this env's races (written into the .ksv). */
  replaySimConfig(): ReplaySimConfig {
    const k = this.config.kart;
    return {
      kartId: k.kartId, speedClass: k.speedClass, engineGrade: k.engineGrade, visual: { ...k.visual },
      collision: { ...k.collision }, charger: this.config.charger,
      frameMs: this.config.frameMs, tickMs: this.config.tickMs, laps: this.track.laps,
      ...(k.flyingPet ? { flyingPet: { ...k.flyingPet } } : {}),
    };
  }

  get world(): any { return this.track.world; }
  /** A full race from the start line (start drills start there too but are not races). */
  get isOfficialRun(): boolean { return this.official && !this.drill; }
  get isStartDrill(): boolean { return this.drill; }
  /** Milliseconds until GO (≤ 0 once the race has started; always ≤ 0 for practice runs). */
  get msToGo(): number { return this.stepper.msToGo; }
  /** Time since GO. */
  get raceTimeMs(): number { return -this.msToGo; }

  /**
   * Start a new episode. `official` forces the start line (true) or a mid-track
   * start (false); `drill` forces a start drill. Otherwise drawn from the config.
   */
  reset(options: { official?: boolean; drill?: boolean; recordTrace?: boolean } = {}): Float32Array {
    this.drill = options.drill ?? (options.official === undefined && this.config.startDrillProbability > 0 &&
      this.random() < this.config.startDrillProbability);
    this.official = this.drill || (options.official ?? this.random() < this.config.officialStartProbability);
    this.trace = options.recordTrace ? [] : undefined;
    this.input.clear();
    this.kart.cancelControls();
    if (this.official) this.placeAt(this.track.start, undefined);
    else this.placeMidTrack();
    if (!this.official) this.applyPracticeExtras();

    this.coordinator?.dispose();
    this.coordinator = new K.NormalRaceCoordinator("solo", this.world, this.kart, undefined,
      { isSoloMode: () => true, isMultiplayerMode: () => false });
    this.stepper.coordinator = this.coordinator;
    // An official race starts locked for the countdown; practice runs start moving at once.
    // Any later physics time works; the clock only uses differences.
    this.stepper.begin(this.stepper.nowMs + 1000, this.official);
    this.tick = 0;
    this.startDistance = this.world.getRouteState(this.kart).distance;
    this.progress = 0;
    this.bestProgress = 0;
    this.progressHistory = [0];
    this.lastGauge = this.kart.runtime.committedGauge;
    this.lastPending = this.kart.runtime.pendingGauge;
    this.slide = undefined;
    this.slidePending = this.kart.runtime.pendingGauge;
    this.last500AtMs = -1;
    this.lastAction = NEUTRAL_ACTION;
    this.animationSlot = 0;
    this.driftMs = 0;
    this.cornerIndex = -1;
    this.cornerDrifted = false;
    this.driftSteer = 0;
    this.lastEndRelease = false;
    this.pendingRelease = undefined;
    this.cornerEntrySpeed = 0;
    this.skill = freshSkill();
    this.lastNitroCancelTick = -1e9;
    this.dragRun = 0;
    this.slidePresses = 0;
    this.recordTrace();
    // The early countdown: no input matters, so it runs here with no keys held.
    if (this.official && this.config.scriptedStart) this.runScriptedStart();
    else while (this.official && this.msToGo > AGENT_COUNTDOWN_MS) this.advance(NEUTRAL_ACTION);
    return this.observe();
  }

  /** One action step (see RaceStepper.step), with the skill counters that need the keys' moment. */
  private advance(action: KartAction): FrameStepResult {
    const runtime = this.kart.runtime;
    const nitroBefore = isNitroState(runtime.physicsState);
    const stockBefore = runtime.speedSlots[0] === 6;
    const lastAction = this.lastAction;
    const driftingBefore = this.kart.state.drifting === true;
    const activeBefore = runtime.activeDrift === true;
    this.stepNitroCancels = 0;
    this.stepRepresses = 0;
    this.stepDriftPress = false;
    this.stepCounterDrift = false;
    const result = this.stepper.step(action, () => {
      if (!this.released) return;
      if (action.boost === 1 && lastAction.boost !== 1) {
        this.skill.boostPresses += 1;
        if (stockBefore && this.input.boostUses === 0) this.skill.rejectedBoostPresses += 1;
      }
      if (nitroBefore && action.throttle !== 1 && lastAction.throttle === 1 &&
        !isNitroState(runtime.physicsState)) {
        this.skill.nitroCancels += 1;
        this.stepNitroCancels = 1;
        this.lastNitroCancelTick = this.skill.raceTicks;
      }
    });
    this.lastAction = action;
    if (this.released) this.trackDrift(action, lastAction, driftingBefore, activeBefore, result.wallHit);
    this.gaugeFills = result.gaugeFills;
    this.wastedFill = result.wastedFill;
    this.animationSlot = this.stepper.animationSlot;
    this.driftMs = runtime.activeDrift ? this.driftMs + this.config.tickMs : 0;
    this.tick += 1;
    if (this.trace) {
      const input = this.input;
      const events =
        (input.startBoosts > 0 ? TRACE_EVENT.startBoost : 0) |
        (input.miniBoosts > 0 ? TRACE_EVENT.miniBoost : 0) |
        (input.boostUses > 0 ? TRACE_EVENT.nitro : 0) |
        (result.wallHit ? TRACE_EVENT.wallHit : 0) |
        (input.driftStarts > 0 ? TRACE_EVENT.driftStart : 0) |
        (this.gaugeFills > 0 ? TRACE_EVENT.gaugeFull : 0);
      this.recordTrace(action, events);
    }
    return result;
  }

  step(action: KartAction): StepResult {
    const cfg = this.config;
    const speedBefore = this.kart.displaySpeedKmh();
    const hadFirstFill = this.skill.firstFillMs >= 0;
    const hadFirstNitro = this.skill.firstNitroMs >= 0;
    const stockBefore = this.kart.runtime.speedSlots[0] === 6;
    const nitroAtStart = isNitroState(this.kart.runtime.physicsState);
    const stepResult = this.advance(action);
    const route = stepResult.route;

    const progress = route.distance - this.startDistance;
    const wallHit = stepResult.wallHit;
    let reward = progress - this.progress;
    if (wallHit) reward -= cfg.wallPenalty;
    const runtime = this.kart.runtime;
    const gaugeMax = this.kart.tuning.driftMaxGauge;
    const inNitro = isNitroState(runtime.physicsState);
    const endgame = cfg.endgameNoGauge && this.nitroReachesFinish(progress);
    // In the endgame a straight drift is as useless as one with a full stock.
    const context: DriveContext = endgame && this.driveContext(route) !== "corner" ? "straight-nitro" : this.driveContext(route);
    if (endgame) {
      // Gauge charge can no longer be used before the finish: no gauge reward.
    } else if (cfg.gaugeRewardLive) {
      // Drift charge gained this step (pendingGauge only grows while drifting).
      const driftGain = Math.max(0, runtime.pendingGauge - this.lastPending);
      if (cfg.gaugeReward > 0 && driftGain > 0 && !(cfg.gaugeRewardContext && context === "straight-nitro")) {
        reward += cfg.gaugeReward * driftGain / gaugeMax;
      }
    } else {
      // Committed gauge gained this step; a gauge that filled and became a nitro drops back by one full gauge.
      const gained = runtime.committedGauge - this.lastGauge + this.gaugeFills * gaugeMax;
      if (cfg.gaugeReward > 0 && gained > 0) reward += cfg.gaugeReward * gained / gaugeMax;
    }
    this.lastGauge = runtime.committedGauge;
    this.lastPending = runtime.pendingGauge;
    if (this.msToGo <= 0) {
      if (this.trackSlide(context)) reward -= cfg.smallSlidePenalty;
      const rt = this.kart.runtime;
      const heldGauge = !inNitro && rt.speedSlots[0] !== 6 && rt.pendingGauge > 0
        && rt.committedGauge + rt.pendingGauge >= this.kart.tuning.driftMaxGauge;
      if (heldGauge) {
        this.skill.heldGaugeTicks += 1;
        reward -= cfg.heldGaugePenalty * cfg.tickMs / 1000;
      }
      const dragging = context === "corner" && this.kart.state.drifting === true
        && this.kart.displaySpeedKmh() > cfg.dragDriftKmh;
      // Drift-key presses per slide (tire marks start to end): beyond slidePressLimit each one costs.
      // A counter-drift (反胎) starts the count again: it is the drift into the next corner.
      if (this.stepCounterDrift) this.slidePresses = 0;
      if (this.stepDriftPress && ++this.slidePresses > cfg.slidePressLimit) {
        this.skill.slideExtraPresses += 1;
        reward -= cfg.slideExtraPressPenalty;
      }
      if (!this.stepDriftPress && this.kart.state.drifting !== true && this.kart.runtime.activeDrift !== true) {
        this.slidePresses = 0;
      }
      // A drift-key press restarts the run: the drag must be stretched with the arrows.
      const pressBreak = cfg.dragDriftOnePress && this.stepDriftPress;
      this.dragRun = dragging && !pressBreak ? this.dragRun + 1 : 0;
      const dragMinTicks = Math.max(1, Math.round(cfg.dragDriftMinS * 1000 / cfg.tickMs));
      if (this.dragRun === dragMinTicks) this.skill.dragDrifts += 1;
      if (this.dragRun > dragMinTicks && !(cfg.heldGaugePenalty > 0 && heldGauge)) {
        this.skill.dragDriftTicks += 1;
        reward += cfg.dragDriftReward * cfg.tickMs / 1000;
      }
      // Anywhere, corners too: a drag drift (拖飄) through a corner can top it as well.
      if (this.kart.displaySpeedKmh() > cfg.straightFastKmh) {
        this.skill.straightFastTicks += 1;
        reward += cfg.straightSpeedReward * cfg.tickMs / 1000;
      }
      if (context !== "corner") {
        const marks = this.kart.state.drifting === true;
        if (marks) this.skill.straightMarkTicks += 1;
        if (marks && context === "straight-nitro") {
          this.skill.straightNitroMarkTicks += 1;
          reward -= cfg.straightMarkPenalty * cfg.tickMs / 1000;
        }
        if (marks && context === "straight-empty") reward -= cfg.straightEmptyMarkPenalty * cfg.tickMs / 1000;
        if (inNitro) {
          this.skill.straightNitroBoostTicks += 1;
          if (!marks) {
            this.skill.straightCleanBoostTicks += 1;
            this.skill.straightCleanBoostSpeedSum += this.kart.displaySpeedKmh();
          }
        }
      }
      if (this.kart.runtime.speedSlots[0] === 6 && !inNitro) {
        this.skill.idleNitroTicks += 1;
        const state = this.kart.runtime.physicsState;
        if (state === 0 || state === 18) {
          this.skill.idleNitroFireableTicks += 1;
          reward -= cfg.idleNitroPenalty * cfg.tickMs / 1000;
        }
      }
    }
    if (this.input.driftStarts > 0 && context === "straight-empty") reward -= cfg.straightDriftStartCost;
    if (this.input.driftStarts > 0 && context === "straight-nitro") reward -= cfg.straightDriftPenalty;
    const miniBoosts = this.input.miniBoosts;
    if (miniBoosts > 0 && context !== "corner") this.skill.straightMiniBoosts += miniBoosts;
    // No 小噴 reward on a straight with both slots full (or in the endgame): no drifting there at all.
    // stockBefore: slot 0 before this step (a 小噴 can come from the same press that would have fired it).
    if (!(cfg.miniBoostFirstGaugeOnly && hadFirstFill) && !(cfg.gaugeRewardContext && context === "straight-nitro")
      && !(cfg.miniBoostNoStockOnly && (stockBefore || this.kart.runtime.speedSlots[0] === 6))
      && !(cfg.miniBoostNoNitro && (nitroAtStart || inNitro
        || this.skill.raceTicks - this.lastNitroCancelTick <= MINI_BOOST_CANCEL_TICKS)))
      reward += cfg.miniBoostReward * miniBoosts;
    if (inNitro) reward += cfg.nitroReward * cfg.tickMs / 1000;
    reward += cfg.cornerDriftReward * this.trackSkill(route, inNitro, context);
    // Drift quality: each drift costs a little, re-pressing mid-drift more; a wide mark in a corner pays.
    reward -= cfg.driftStartCost * this.input.driftStarts;
    reward -= cfg.driftRepressCost * this.stepRepresses;
    if (cfg.driftWidthReward > 0 && this.released && this.kart.state.drifting === true && context === "corner")
      reward += cfg.driftWidthReward * this.markWidth() * cfg.tickMs / 1000;
    reward -= cfg.nitroCancelPenalty * this.stepNitroCancels;
    // The start (races and start drills from the start line).
    if (this.official) {
      if (!hadFirstFill && this.skill.firstFillMs >= 0)
        reward += cfg.firstGaugeReward * Math.max(0, 1 - this.skill.firstFillMs / 1000 / cfg.firstGaugeHorizonS);
      if (!hadFirstNitro && this.skill.firstNitroMs >= 0)
        reward += cfg.firstNitroReward * Math.max(0, 1 - this.skill.firstNitroMs / 1000 / cfg.firstGaugeHorizonS);
    }
    this.progress = progress;
    this.bestProgress = Math.max(this.bestProgress, progress);

    const raceTimeMs = this.raceTimeMs;
    const info: StepInfo = {
      tick: this.tick, raceTimeMs, progress, lap: route.lap,
      speedKmh: this.kart.displaySpeedKmh(), wallHit, miniBoosts,
      startBoosts: this.input.startBoosts, gaugeFills: this.gaugeFills,
      boostUses: this.input.boostUses, driftStarts: this.input.driftStarts,
    };
    // During the countdown the kart is locked: nothing can end the episode yet.
    if (raceTimeMs <= 0) {
      return { observation: this.observe(), reward, terminated: false, truncated: false, info };
    }
    this.progressHistory.push(progress);
    if (this.official && this.last500AtMs < 0 && progress >= this.track.laps * this.track.lapLength - 500)
      this.last500AtMs = raceTimeMs;
    let terminated = false;
    let truncated = false;
    const stuckTicks = Math.round(cfg.stuckSeconds * 1000 / cfg.tickMs);
    if (this.official && this.stepper.finishClockMs !== undefined) {
      terminated = true;
      info.endReason = "finished";
      info.finishTimeMs = this.stepper.finishClockMs - COUNTDOWN_MS;
      const slots = this.kart.runtime.speedSlots;
      this.skill.finishStock = (slots[0] === 6 ? 1 : 0) + (slots[1] === 6 ? 1 : 0);
      if (this.last500AtMs >= 0) this.skill.last500Ms = info.finishTimeMs - this.last500AtMs;
    } else if (cfg.wallEndSpeedLossKmh > 0 && wallHit && raceTimeMs > WALL_END_GRACE_MS &&
      speedBefore - this.kart.displaySpeedKmh() >= cfg.wallEndSpeedLossKmh) {
      terminated = true;
      info.endReason = "wall";
    } else if (this.kart.body.position.y < -5) {
      terminated = true;
      info.endReason = "fell";
    } else if (this.kart.consumeAutomaticResetRequest() || this.kart.consumeRailResetRequest()) {
      terminated = true;
      info.endReason = "auto-reset";
    } else if (this.bestProgress - progress > cfg.wrongWayMeters) {
      terminated = true;
      info.endReason = "wrong-way";
    } else if (this.progressHistory.length > stuckTicks &&
      progress - this.progressHistory[this.progressHistory.length - 1 - stuckTicks]! < cfg.stuckMeters) {
      terminated = true;
      info.endReason = "stuck";
    } else if (this.drill && raceTimeMs >= 1000 * cfg.startDrillSeconds) {
      truncated = true;
      info.endReason = "drill-end";
    } else if (raceTimeMs >= 1000 * (this.official ? cfg.raceTimeLimit : cfg.practiceTimeLimit)) {
      truncated = true;
      info.endReason = "time-limit";
    }
    if (terminated || truncated) info.skill = this.finalSkill();
    return { observation: this.observe(), reward, terminated, truncated, info };
  }

  /**
   * The whole countdown on a script (see EnvConfig.scriptedStart): ↑ released,
   * pressed on the first step whose keys land inside the start-boost window
   * (keys apply on the step's first frame), held until the race is released.
   */
  private runScriptedStart(): void {
    const frameMs = this.config.frameMs;
    let pressed = false;
    while (this.msToGo > 0) {
      if (!pressed && this.msToGo - frameMs <= START_BOOST_WINDOW_MS) pressed = true;
      this.advance(pressed ? { steer: 0, throttle: 1, drift: 0, boost: 0 } : NEUTRAL_ACTION);
      if (this.input.startBoosts > 0) this.skill.startBoost = 1;
    }
  }

  /** Official runs: the running nitro plus the stock already reach the finish line (EnvConfig.endgameNoGauge). */
  private nitroReachesFinish(progress: number): boolean {
    if (!this.official || this.drill) return false;
    const runtime = this.kart.runtime;
    const nitroMs = Math.max(1, this.kart.tuning.normalBoosterTime);
    const running = isNitroState(runtime.physicsState) ? Math.max(0, runtime.stateRemainingMs) : 0;
    const stock = runtime.speedSlots.filter((slot: number) => slot === 6).length;
    const speed = Math.max(this.kart.displaySpeedKmh(), 150) / 3.6;
    const remaining = this.track.laps * this.track.lapLength - progress;
    return (running + stock * nitroMs) / 1000 * speed >= remaining;
  }

  /**
   * Drift quality counters for one step after GO: drift spans, the tire-mark
   * gap (cos slip angle), drift-key re-presses, and how each drift ended.
   *   counter-steer (最佳化): drift key still held, arrow switched to the other side
   *   counter-drift (反胎): drift key released, then pressed again with the other
   *     arrow within COUNTER_DRIFT_WINDOW_MS
   *   release: drift key or arrow released (or the physics ended it)
   *   wall: the drift ended in a step with a wall hit
   */
  private trackDrift(action: KartAction, last: KartAction, driftingBefore: boolean, activeBefore: boolean,
    wallHit: boolean): void {
    const s = this.skill;
    const runtime = this.kart.runtime;
    const clock = this.clockMs;
    const opposite = (a: number, b: number) => (a === 1 && b === 2) || (a === 2 && b === 1);
    if (this.pendingRelease && clock - this.pendingRelease.atMs > COUNTER_DRIFT_WINDOW_MS) {
      s.driftEndRelease += 1;
      this.pendingRelease = undefined;
    }
    const pressed = action.drift === 1 && last.drift !== 1;
    if (pressed) this.stepDriftPress = true;
    if (pressed) {
      if (this.pendingRelease && opposite(this.pendingRelease.steer, action.steer)) {
        s.driftEndCounterDrift += 1;
        this.pendingRelease = undefined;
        this.stepCounterDrift = true;
      } else if (driftingBefore && opposite(this.driftSteer, action.steer)) {
        // A counter-drift however the keys were released (arrow first, or a longer gap): never a re-press.
        s.driftEndCounterDrift += 1;
        this.stepCounterDrift = true;
        if (this.lastEndRelease) { s.driftEndRelease -= 1; this.lastEndRelease = false; }
      } else if (driftingBefore) {
        // Only a re-press toward the same side is the mid-drift spamming that costs.
        s.driftRepresses += 1;
        this.stepRepresses = 1;
      }
    }
    const active = runtime.activeDrift === true;
    if (!activeBefore && active) {
      s.drifts += 1;
      this.driftSteer = action.steer;
      this.lastEndRelease = false;
    } else if (activeBefore && !active) {
      this.lastEndRelease = false;
      if (wallHit) s.driftEndWall += 1;
      else if (action.drift === 1 && last.drift === 1 && opposite(this.driftSteer, action.steer)) s.driftEndCounterSteer += 1;
      else if (action.drift !== 1 && last.drift === 1) this.pendingRelease = { atMs: clock, steer: this.driftSteer };
      else { s.driftEndRelease += 1; this.lastEndRelease = true; }
    }
    if (this.kart.state.drifting === true) {
      s.driftTicks += 1;
      s.driftWidthSum += this.markWidth();
    }
  }

  /**
   * Slide (tire-mark span) bookkeeping: count it and class it by the gauge it
   * charged when it ends. True when a small slide off a corner just ended.
   */
  private trackSlide(context: DriveContext): boolean {
    const drifting = this.kart.state.drifting === true;
    const runtime = this.kart.runtime;
    // Charge gained this step (pendingGauge grows while the gauge window is open and resets when a new one opens).
    const gain = Math.max(0, runtime.pendingGauge - this.slidePending);
    this.slidePending = runtime.pendingGauge;
    if (drifting && !this.slide) this.slide = { context, gauge: 0 };
    if (this.slide) this.slide.gauge += gain;
    if (!drifting && this.slide) {
      const s = this.skill, gauges = this.slide.gauge / this.kart.tuning.driftMaxGauge;
      const straight = this.slide.context !== "corner";
      s.slides += 1;
      if (gauges < SMALL_DRIFT_GAUGE) s.smallSlides += 1;
      if (straight) {
        if (gauges < SMALL_DRIFT_GAUGE) s.straightSmallSlides += 1;
        s.straightSlideGauge += gauges;
        if (gauges >= BIG_DRIFT_GAUGE) s.bigStraightSlides += 1;
      }
      this.slide = undefined;
      return straight && gauges < SMALL_DRIFT_GAUGE;
    }
    return false;
  }

  /** The tire-mark gap of the current motion: cos(slip angle), 1 = widest (no slip). */
  private markWidth(): number {
    const f = this.kart.runtime.localForwardSpeed, l = this.kart.runtime.localRightSpeed;
    const v = Math.hypot(f, l);
    return v > 1 ? Math.abs(f) / v : 1;
  }

  /** Skill counters with any drift release still waiting to be classed counted as a release. */
  private finalSkill(): SkillStats {
    const s = { ...this.skill };
    if (this.pendingRelease) s.driftEndRelease += 1;
    return s;
  }

  /**
   * In a corner (with lead-in), or on a straight with a nitro in stock, or
   * without one. A running nitro does not count: with none in stock the
   * straight is the place to drift (斷位) for the next one.
   */
  private driveContext(route: any): DriveContext {
    if (cornerAt(this.corners, lapDistance(this.corners, route), this.config.cornerLeadInMeters,
      this.config.cornerLeadOutMeters) >= 0) return "corner";
    const slots = this.kart.runtime.speedSlots;
    const stocked = this.config.straightRuleBothSlots ? slots[0] === 6 && slots[1] === 6 : slots[0] === 6;
    return stocked ? "straight-nitro" : "straight-empty";
  }

  /**
   * Update the episode's skill counters for this step. Returns 1 the first
   * time the kart drifts in a corner (for cornerDriftReward), else 0.
   */
  private trackSkill(route: any, inNitro: boolean, context: DriveContext): number {
    const s = this.skill;
    // A start boost can come up to 100 ms before GO.
    if (this.official && this.input.startBoosts > 0) s.startBoost = 1;
    if (this.msToGo > 0) return 0;
    if (this.input.driftStarts > 0) {
      if (context === "corner") s.cornerDriftStarts += 1;
      else if (context === "straight-nitro") s.straightNitroDriftStarts += 1;
      else s.straightEmptyDriftStarts += 1;
    }
    s.raceTicks += 1;
    if (inNitro) s.nitroTicks += 1;
    if (this.official) {
      if (s.firstNitroMs < 0 && this.input.boostUses > 0) s.firstNitroMs = this.raceTimeMs;
      if (s.startProgress < 0 && this.raceTimeMs >= 1000 * this.config.startDrillSeconds)
        s.startProgress = route.distance - this.startDistance;
    }
    if (this.gaugeFills > 0 && s.firstFillMs < 0) s.firstFillMs = this.raceTimeMs;
    if (s.firstFillMs >= 0) {
      s.ticksAfterFirstFill += 1;
      if (inNitro) s.nitroTicksAfterFirstFill += 1;
    }
    if (this.wastedFill) s.wastedFills += 1;

    const index = cornerAt(this.corners, lapDistance(this.corners, route), this.config.cornerLeadInMeters);
    if (index !== this.cornerIndex) {
      const speed = this.kart.displaySpeedKmh();
      if (this.cornerIndex >= 0) {
        s.cornersPassed += 1;
        if (this.cornerDrifted) s.cornersDrifted += 1;
        s.cornerSpeedKeptSum += this.cornerEntrySpeed > 1 ? speed / this.cornerEntrySpeed : 1;
      }
      if (index >= 0) this.cornerEntrySpeed = speed;
      this.cornerIndex = index;
      this.cornerDrifted = false;
    }
    // Drifted = sliding in the corner: the drift itself, or the slide it leaves after an early counter-steer.
    if (index >= 0 && !this.cornerDrifted && (this.kart.runtime.activeDrift || this.kart.state.drifting === true)) {
      this.cornerDrifted = true;
      return 1;
    }
    return 0;
  }

  /** The recorded frames of this episode when reset() was called with recordTrace. */
  getTrace(): TraceFrame[] | undefined { return this.trace; }

  /** Kart-relative view of the world, every value roughly in [-1, 1]. */
  observe(): Float32Array {
    const obs = new Float32Array(OBS_SIZE);
    const kart = this.kart;
    const body = kart.body;
    const runtime = kart.runtime;
    let i = 0;
    obs[i++] = runtime.localForwardSpeed / 50;
    obs[i++] = runtime.localRightSpeed / 20;
    obs[i++] = body.angularVelocity.y / 5;

    // Route ahead: where the point is (ahead, right) and where the road points.
    for (const distance of LOOKAHEAD_M) {
      const sample = this.world.sampleRoute(kart, distance);
      if (!sample.sampled) { i += 3; continue; }
      const offset = sub(sample.point, body.position);
      const ahead = dot(offset, body.forward);
      const right = dot(offset, body.right);
      const angle = Math.atan2(right, ahead);
      obs[i++] = Math.sin(angle);
      obs[i++] = Math.cos(angle);
      obs[i++] = Math.atan2(dot(sample.direction, body.right), dot(sample.direction, body.forward)) / Math.PI;
    }

    // Distance to walls along rays in the kart's ground plane (1 = nothing within range).
    const origin = {
      x: body.position.x + body.up.x * 0.5,
      y: body.position.y + body.up.y * 0.5,
      z: body.position.z + body.up.z * 0.5,
    };
    for (const degrees of RAY_ANGLES_DEG) {
      const radians = degrees * Math.PI / 180;
      const c = Math.cos(radians) * RAY_LENGTH_M;
      const s = Math.sin(radians) * RAY_LENGTH_M;
      const movement = {
        x: body.forward.x * c + body.right.x * s,
        y: body.forward.y * c + body.right.y * s,
        z: body.forward.z * c + body.right.z * s,
      };
      const fraction = this.world.surface.queryBest(origin, movement, true);
      obs[i++] = Number.isFinite(fraction) ? Math.min(1, Math.max(0, fraction)) : 1;
    }

    // Distance from the route line, and whether the wheels touch the road.
    const here = this.world.sampleRoute(kart, 0);
    obs[i++] = here.sampled ? Math.max(-1, Math.min(1, dot(sub(body.position, here.point), body.right) / 15)) : 0;
    obs[i++] = kart.wheels.grounded ? 1 : 0;

    // Drift, boost state, gauge and boosters in stock.
    obs[i++] = runtime.activeDrift || runtime.driftDecay > 0 ? 1 : 0;
    obs[i++] = runtime.physicsState >= 1 && runtime.physicsState <= 11 ? 1 : 0;
    obs[i++] = runtime.committedGauge / kart.tuning.driftMaxGauge;
    obs[i++] = runtime.speedSlots.filter((slot: number) => slot >= 0).length / runtime.speedSlots.length;

    // Countdown: how long until GO (1 = AGENT_COUNTDOWN_MS away, 0 = now or started), and whether locked.
    obs[i++] = Math.max(0, Math.min(1, this.msToGo / AGENT_COUNTDOWN_MS));
    obs[i++] = this.released ? 0 : 1;

    // Previous action, one-hot (3 + 3 + 2 + 2).
    const a = this.lastAction;
    obs[i + a.steer] = 1; i += 3;
    obs[i + a.throttle] = 1; i += 3;
    obs[i + a.drift] = 1; i += 2;
    obs[i + a.boost] = 1; i += 2;

    // Skill block (SKILL_OBS values).
    // Slip angle: direction of travel vs. the nose, ±1 = ±90°.
    const forwardSpeed = runtime.localForwardSpeed, sideSpeed = runtime.localRightSpeed;
    obs[i++] = Math.hypot(forwardSpeed, sideSpeed) > 1
      ? Math.atan2(sideSpeed, Math.abs(forwardSpeed)) / (Math.PI / 2) : 0;
    // Drift in progress and how long it has lasted (1 = 1.5 s or more).
    obs[i++] = runtime.activeDrift ? 1 : 0;
    obs[i++] = Math.min(1, this.driftMs / 1500);
    // Gauge of the drift in progress, not yet committed.
    obs[i++] = Math.min(1, runtime.pendingGauge / kart.tuning.driftMaxGauge);
    // Mini-boost window (press ↑ now for 小噴): open, and time left (window is 0.5 s).
    obs[i++] = runtime.driftLifecycleB50 > 0 ? 1 : 0;
    obs[i++] = Math.min(1, runtime.driftLifecycleB50 / 0.5);
    // Boost state, one-hot: start boost, mini boost, nitro, dual (二段). All 0 = no boost.
    const state = runtime.physicsState;
    obs[i++] = state === 1 ? 1 : 0;
    obs[i++] = state === 2 ? 1 : 0;
    obs[i++] = state === 3 || state === 4 ? 1 : 0;
    obs[i++] = state === 10 ? 1 : 0;
    // Boost time left, 1 = a full nitro.
    obs[i++] = state !== 0 ? Math.min(1, Math.max(0, runtime.stateRemainingMs) /
      Math.max(1, kart.tuning.normalBoosterTime)) : 0;
    // Transformed (boost thrust is higher).
    obs[i++] = TransformAnimation.isTransformed(this.animationSlot) ? 1 : 0;
    // Corners: in one now, metres to the next one (1 = 100 m or more), and its turn (±1 = ±180°, > 0 left).
    const d = lapDistance(this.corners, this.world.getRouteState(kart));
    const inCorner = cornerAt(this.corners, d);
    const next = inCorner >= 0 ? { index: inCorner, distance: 0 } : nextCorner(this.corners, d);
    obs[i++] = inCorner >= 0 ? 1 : 0;
    obs[i++] = next.index >= 0 ? Math.min(1, next.distance / 100) : 1;
    obs[i++] = next.index >= 0 ? this.corners.corners[next.index]!.turn / Math.PI : 0;
    return obs;
  }

  private placeAt(frame: RouteFrame, section: number | undefined): void {
    this.kart.resetFromRouteFrame(frame);
    if (section === undefined) {
      this.world.resetRouteState(this.kart, this.kart.body.position);
    } else {
      this.world.routeStates.set(this.kart, {
        section, lap: 1, localDistance: 0, completedDistance: 0, distance: 0,
        resetAux68: 0, resetAux74: 0, resetAux80: 0, resetAux8C: 0,
      });
      this.world.refreshRouteProjection(this.kart, this.kart.body.position);
    }
  }

  /** Practice starts: nitros in stock and a running start (see EnvConfig). */
  private applyPracticeExtras(): void {
    const cfg = this.config;
    const runtime = this.kart.runtime;
    const nitros = Math.max(0, Math.min(runtime.speedSlots.length, Math.round(cfg.practiceNitros)));
    for (let k = 0; k < nitros; k++) runtime.speedSlots[k] = 6;
    this.kart.state.nitro = nitros;
    if (cfg.practiceSpeedKmh > 0) {
      const v = cfg.practiceSpeedKmh / 3.6;
      const f = this.kart.body.forward;
      Object.assign(this.kart.body.linearVelocity, { x: f.x * v, y: f.y * v, z: f.z * v });
    }
  }

  /**
   * A random route frame on the course, standing still: anywhere, or with
   * probability `cornerStartProbability` just before a random corner.
   */
  private placeMidTrack(): void {
    const sections = this.track.sections;
    const total = this.track.lapLength;
    let target = this.random() * total;
    const corners = this.corners.corners;
    if (corners.length > 0 && this.config.cornerStartProbability > 0 &&
      this.random() < this.config.cornerStartProbability) {
      const corner = corners[Math.floor(this.random() * corners.length)]!;
      target = ((corner.start - this.config.cornerLeadMeters) % total + total) % total;
    }
    for (let s = 0; s < sections.length; s++) {
      const section = sections[s]!;
      if (target > section.length || section.frames.length < 2) { target -= section.length; continue; }
      const index = Math.min(section.frames.length - 2,
        Math.floor(target / section.length * (section.frames.length - 1)));
      this.placeAt(section.frames[index]!, s);
      return;
    }
    this.placeAt(this.track.start, undefined);
  }

  private recordTrace(action: KartAction = NEUTRAL_ACTION, events = 0): void {
    if (!this.trace) return;
    const body = this.kart.body;
    const runtime = this.kart.runtime;
    const route = this.world.getRouteState(this.kart);
    this.trace.push({
      timeMs: this.clockMs,
      position: { ...body.position }, forward: { ...body.forward },
      right: { ...body.right }, up: { ...body.up },
      rotation: { ...K.bodyQuaternion({ right: body.right, forward: body.forward, up: body.up }) },
      speedKmh: this.kart.displaySpeedKmh(),
      drifting: this.kart.state.drifting === true,
      physicsState: runtime.physicsState,
      driftVisual: this.kart.driftVisualRuntime().active === true,
      instantAcceleration: runtime.instantAccelerationActive === true,
      progress: route.distance - this.startDistance,
      lap: route.lap,
      keys: [action.steer, action.throttle, action.drift, action.boost],
      events,
      committedGauge: runtime.committedGauge,
      pendingGauge: runtime.pendingGauge,
    });
  }
}
