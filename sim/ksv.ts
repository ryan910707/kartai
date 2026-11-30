/**
 * Turns a recorded race (env trace) into a `.ksv` ghost file that KartSim can
 * import and play back in its OB replay viewer.
 *
 * Uses the game's own encoder: the frames go through the same 100 ms ghost
 * recorder, status encoding, header builder and compressed file writer the
 * time-attack record export uses (generated/timeattack.js → Pt, ph0, Ff).
 */
import path from "node:path";
import { KARTSIM_ROOT, importPath } from "./kartsim.ts";
import type { TraceFrame } from "./env.ts";
import { actionState, checkpointDue, encodeKeyLog as encodeLog, parseKeyLog,
  type KartaiKeyLog, type ReplaySimConfig } from "../../KartSim/client/src/kartai/replay-core.ts";

let timeattackPromise: Promise<any> | undefined;
function timeattack(): Promise<any> {
  // Loaded on demand: the module is large and training does not need it.
  return timeattackPromise ??= importPath(path.join(KARTSIM_ROOT, "client/src/generated/timeattack.js"));
}

/** zCeiling of every p3553 track except transformer_R02 (generated/timeattack.js `B6`). */
export function zCeilingFor(trackId: string): number {
  return trackId.toLowerCase() === "transformer_r02" ? 3000 : 1500;
}

export interface KsvMetadata {
  trackId: string;
  kartId: number;
  /** Finish time shown as the record (ms). */
  elapsedMs: number;
  playerName?: string;
  /** Time-attack speed class; 7 = 标准 (国服). */
  speed?: number;
  /** Character item id; 1 = 宝宝, the default rider. */
  character?: number;
  /** The env settings of the run: with them the file can be re-run in the game (true replay, KARTAI_KEYS/2). */
  sim?: ReplaySimConfig;
}

/**
 * The AI's key presses and the recipe to re-run its race, carried in the
 * .ksv header's `description` (format: KartSim/client/src/kartai/replay-core.ts,
 * KARTAI_KEYS/2). The key overlay and the in-game true replay read it back.
 */
export { KEY_LOG_PREFIX, type KartaiKeyLog as KeyLog } from "../../KartSim/client/src/kartai/replay-core.ts";

/** Key changes, events, and (v2, with `sim`) checkpoints and the finish time of a recorded race. */
export function buildKeyLog(frames: TraceFrame[], sim?: ReplaySimConfig, finishMs?: number): KartaiKeyLog {
  const log: KartaiKeyLog = { dt: frames.length > 1 ? frames[1]!.timeMs - frames[0]!.timeMs : 32, k: [], e: [] };
  let previous = -1;
  let previousTime = -Infinity;
  const chk: number[] = [];
  for (const frame of frames) {
    const [steer, throttle, drift, boost] = frame.keys;
    const state = actionState({ steer, throttle, drift, boost });
    if (state !== previous) log.k.push(frame.timeMs, state);
    previous = state;
    if (frame.events) log.e.push(frame.timeMs, frame.events);
    if (frame.timeMs === 0 || checkpointDue(previousTime, frame.timeMs))
      chk.push(frame.timeMs, frame.position.x, frame.position.y, frame.position.z,
        frame.committedGauge ?? 0, frame.pendingGauge ?? 0);
    previousTime = frame.timeMs;
  }
  if (sim) {
    log.sim = sim;
    log.chk = chk;
    if (finishMs !== undefined) log.finish = finishMs;
  }
  return log;
}

export function encodeKeyLog(frames: TraceFrame[], sim?: ReplaySimConfig, finishMs?: number): string {
  return encodeLog(buildKeyLog(frames, sim, finishMs));
}

export function decodeKeyLog(text: string): KartaiKeyLog | undefined {
  return parseKeyLog(text);
}

export async function traceToKsv(frames: TraceFrame[], meta: KsvMetadata): Promise<Uint8Array> {
  if (frames.length < 2) throw new Error("軌跡太短，無法產生回放");
  const { Pt, ph0 } = await timeattack();
  const service = new Pt();
  const zCeiling = zCeilingFor(meta.trackId);
  const recording = {
    frames: frames.map(frame => ({
      stageTimeMs: frame.timeMs,
      position: frame.position,
      rotation: frame.rotation,
      state: {
        stateCode: frame.physicsState,
        driftActive: frame.driftVisual,
        instantAccelerationActive: frame.instantAcceleration,
        motionRequest: undefined,
      },
    })),
    metadata: {
      equipment: {
        character: meta.character ?? 1, kart: meta.kartId, kartPaint: 0, characterColor: 0,
        plate: 0, goggle: 0, balloon: 0, headBand: 0, headphone: 0, handGearL: 0,
        plateText: "", startSlot: 0, playerName: meta.playerName ?? "AI",
      },
      trackId: meta.trackId,
      summary: { elapsedMs: meta.elapsedMs },
      speed: meta.speed ?? 7,
    },
  };
  const encoded = service.ksvEncoder.encode(recording, zCeiling);
  const header = service.ksvHeaderBuilder.build(recording, encoded);
  header.description = encodeKeyLog(frames, meta.sim, meta.sim ? meta.elapsedMs : undefined);
  return ph0(header, zCeiling);
}

/** Decode a `.ksv` with the game's reader (the same call its import menu makes). */
export async function decodeKsv(bytes: Uint8Array, trackId: string): Promise<any> {
  const { Ff } = await timeattack();
  return Ff(bytes, zCeilingFor(trackId));
}
