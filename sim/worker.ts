/**
 * A Node process that hosts K environments and is driven by Python over
 * stdin/stdout.
 *
 * Requests: one JSON object per line on stdin.
 *   {"cmd":"init", "track":"village_I04", "numEnvs":8, "seed":1, "kartId":1587, "config":{...EnvConfig}}
 *   {"cmd":"reset", "official":[true,false,...] | null, "trace":false}
 *   {"cmd":"step", "actions":[s,t,d,b, s,t,d,b, ...]}      (4 ints per env)
 *   {"cmd":"trace", "env":0, "finished":true}               (frames of the last finished episode;
 *                                                            finished:false = the one in progress)
 *   {"cmd":"ksv", "env":0, "elapsedMs":92256, "playerName":"AI"}
 *                                                           (last finished episode as .ksv bytes)
 *   {"cmd":"set_config", "config":{...}}                      (change reward weights etc. of every env,
 *                                                            e.g. to anneal shaping; takes effect at once)
 *   {"cmd":"close"}
 *
 * Replies: binary frames on stdout.
 *   u32 little-endian length N, then N bytes of UTF-8 JSON metadata,
 *   then float32 observations (numEnvs × obsSize) for reset/step,
 *   then float32 terminal observations (one per finished env, in env order) for step.
 *
 * A finished env is reset automatically inside `step` (the vector-env
 * convention); its last observation is sent as a terminal observation and
 * its episode summary in `infos[i].episode`.
 *
 * Nothing else may be written to stdout, so console.log is sent to stderr.
 */
import { createInterface } from "node:readline";
import { loadTrack, type TrackBundle } from "./load-track.ts";
import { KartEnv, OBS_SIZE, type EnvConfig, type StepInfo, type TraceFrame } from "./env.ts";
import { traceToKsv } from "./ksv.ts";
import { ACTION_DIMS, actionFromArray } from "./input-bridge.ts";
import { DEFAULT_KART_ID, resolveKartConfig } from "./kart.ts";

console.log = console.error;
console.info = console.error;

interface EpisodeStats {
  return: number;
  length: number;
  wallHits: number;
  miniBoosts: number;
  startBoost: boolean;
  gaugeFills: number;
  boostUses: number;
  driftStarts: number;
  official: boolean;
  drill: boolean;
}

let track: TrackBundle | undefined;
let envs: KartEnv[] = [];
let stats: EpisodeStats[] = [];
let traceOnReset = false;
/** Trace of each env's last finished episode (kept across the automatic reset). */
let finishedTraces: Array<unknown[] | undefined> = [];

function send(meta: unknown, ...arrays: Array<Float32Array | Uint8Array>): void {
  const json = Buffer.from(JSON.stringify(meta), "utf8");
  const header = Buffer.alloc(4);
  header.writeUInt32LE(json.length, 0);
  const parts = [header, json, ...arrays.map(a => Buffer.from(a.buffer, a.byteOffset, a.byteLength))];
  process.stdout.write(Buffer.concat(parts));
}

function freshStats(env: KartEnv): EpisodeStats {
  return { return: 0, length: 0, wallHits: 0, miniBoosts: 0, startBoost: false,
    gaugeFills: 0, boostUses: 0, driftStarts: 0, official: env.isOfficialRun, drill: env.isStartDrill };
}

function resetEnv(i: number, official?: boolean): Float32Array {
  const env = envs[i]!;
  const obs = env.reset({ official, recordTrace: traceOnReset });
  stats[i] = freshStats(env);
  return obs;
}

async function handle(request: any): Promise<void> {
  switch (request.cmd) {
    case "init": {
      track = await loadTrack(request.track);
      const count = request.numEnvs ?? 1;
      // config.flyingPet: a pet folder name (e.g. "dragon") or empty for none; it shapes the kart, not the env.
      const { flyingPet, ...envConfig } = request.config ?? {};
      const kart = await resolveKartConfig(request.kartId ?? DEFAULT_KART_ID, 7, flyingPet || undefined);
      const config: Partial<EnvConfig> = { ...envConfig, kart };
      envs = Array.from({ length: count }, (_, i) =>
        new KartEnv(track!, { ...config, seed: (request.seed ?? 1) * 1000 + i }));
      stats = envs.map(freshStats);
      send({
        ok: true, numEnvs: count, obsSize: OBS_SIZE, actionDims: ACTION_DIMS,
        track: { id: track.trackId, laps: track.laps, lapLength: track.lapLength },
        kart: { kartId: kart.kartId, engineGrade: kart.engineGrade, visual: kart.visual, flyingPet: kart.flyingPet ?? null },
        config: envs[0]!.config,
      });
      return;
    }
    case "reset": {
      traceOnReset = request.trace === true;
      const obs = new Float32Array(envs.length * OBS_SIZE);
      envs.forEach((_, i) => obs.set(resetEnv(i, request.official?.[i] ?? undefined), i * OBS_SIZE));
      send({ ok: true }, obs);
      return;
    }
    case "step": {
      const actions: number[] = request.actions;
      const obs = new Float32Array(envs.length * OBS_SIZE);
      const rewards: number[] = [];
      const dones: boolean[] = [];
      const infos: Array<Record<string, unknown>> = [];
      const terminal: Float32Array[] = [];
      envs.forEach((env, i) => {
        const result = env.step(actionFromArray(actions.slice(i * 4, i * 4 + 4)));
        const s = stats[i]!;
        s.return += result.reward;
        s.length += 1;
        if (result.info.wallHit) s.wallHits += 1;
        s.miniBoosts += result.info.miniBoosts;
        if (result.info.startBoosts > 0) s.startBoost = true;
        s.gaugeFills += result.info.gaugeFills;
        s.boostUses += result.info.boostUses;
        s.driftStarts += result.info.driftStarts;
        rewards.push(result.reward);
        const done = result.terminated || result.truncated;
        dones.push(done);
        const info: Record<string, unknown> = {};
        if (done) {
          const end: StepInfo = result.info;
          info.truncated = result.truncated && !result.terminated;
          info.episode = {
            r: s.return, l: s.length, official: s.official, drill: s.drill,
            endReason: end.endReason, progress: end.progress, lap: end.lap,
            finishTimeMs: end.finishTimeMs ?? null, raceTimeMs: end.raceTimeMs,
            wallHits: s.wallHits, miniBoosts: s.miniBoosts, startBoost: s.startBoost,
            gaugeFills: s.gaugeFills, boostUses: s.boostUses, driftStarts: s.driftStarts,
            ...(end.skill ?? {}),
          };
          terminal.push(result.observation);
          finishedTraces[i] = env.getTrace();
          obs.set(resetEnv(i), i * OBS_SIZE);
        } else {
          obs.set(result.observation, i * OBS_SIZE);
        }
        infos.push(info);
      });
      send({ ok: true, rewards, dones, infos, terminal: terminal.length }, obs, ...terminal);
      return;
    }
    case "trace": {
      // finished: true → the last completed episode; otherwise the one in progress.
      const i = request.env ?? 0;
      const trace = request.finished ? finishedTraces[i] : envs[i]?.getTrace();
      send({ ok: true, trace: trace ?? null });
      return;
    }
    case "ksv": {
      // The last finished episode of one env as a .ksv ghost file (raw bytes follow the JSON).
      const i = request.env ?? 0;
      const frames = finishedTraces[i];
      if (!frames) throw new Error("這個環境還沒有記錄軌跡的完整一局（reset 時要開啟 trace）");
      const bytes = await traceToKsv(frames as TraceFrame[], {
        trackId: track!.trackId, kartId: envs[i]!.config.kart.kartId,
        elapsedMs: request.elapsedMs, playerName: request.playerName ?? "AI",
        sim: envs[i]!.replaySimConfig(),
      });
      send({ ok: true, bytes: bytes.length }, bytes);
      return;
    }
    case "set_config": {
      // Only plain numeric/boolean settings; the kart and the track stay as they are.
      const changes: Record<string, unknown> = request.config ?? {};
      for (const env of envs) {
        for (const [key, value] of Object.entries(changes)) {
          if (!(key in env.config) || key === "kart") throw new Error(`unknown or fixed setting ${key}`);
          (env.config as any)[key] = value;
        }
      }
      send({ ok: true, config: envs[0]?.config });
      return;
    }
    case "close":
      send({ ok: true });
      process.exit(0);
    default:
      send({ ok: false, error: `unknown command ${request.cmd}` });
  }
}

const lines = createInterface({ input: process.stdin });
let queue = Promise.resolve();
lines.on("line", line => {
  if (!line.trim()) return;
  queue = queue.then(() => handle(JSON.parse(line))).catch(error => {
    send({ ok: false, error: error instanceof Error ? error.stack ?? error.message : String(error) });
  });
});
lines.on("close", () => process.exit(0));
