/**
 * A rule-based driver (pure pursuit) used to check the environment, not to
 * be fast: aim at the route point `lookahead` metres ahead and steer toward
 * it, lift or brake when the turn is sharp at speed.
 */
import type { KartEnv } from "./env.ts";
import type { KartAction } from "./input-bridge.ts";

export interface ScriptedDriverOptions {
  /** Base lookahead in metres; grows with speed. */
  lookahead: number;
  /** Ignore angles smaller than this (radians) to avoid steering jitter. */
  deadzone: number;
  /** Above this speed (km/h), lift off for turns sharper than `liftAngle`. */
  liftSpeedKmh: number;
  liftAngle: number;
  /** Above this speed (km/h), brake for turns sharper than `brakeAngle`. */
  brakeSpeedKmh: number;
  brakeAngle: number;
  /** Press nitro on straights whenever one is in stock and no boost is running. */
  useNitro: boolean;
}

export const DEFAULT_DRIVER: ScriptedDriverOptions = {
  lookahead: 12,
  deadzone: 0.04,
  liftSpeedKmh: 110,
  liftAngle: 0.35,
  brakeSpeedKmh: 140,
  brakeAngle: 0.6,
  useNitro: false,
};

const dot = (a: any, b: any) => a.x * b.x + a.y * b.y + a.z * b.z;
/** Whether the boost key was held last tick, per env (a boost fires on the press). */
const lastBoostHeld = new WeakMap<object, boolean>();

export function scriptedAction(env: KartEnv, options: ScriptedDriverOptions = DEFAULT_DRIVER): KartAction {
  // Countdown: keep off the throttle, then press it so the next tick lands just
  // inside the ±100 ms start-boost window around GO.
  if (env.msToGo > 0) {
    return { steer: 0, throttle: env.msToGo <= 100 ? 1 : 0, drift: 0, boost: 0 };
  }
  const kart = env.kart;
  const body = kart.body;
  const speedKmh = kart.displaySpeedKmh();
  const lookahead = options.lookahead + speedKmh * 0.08;
  const sample = env.world.sampleRoute(kart, lookahead);
  if (!sample.sampled) return { steer: 0, throttle: 1, drift: 0, boost: 0 };

  const offset = {
    x: sample.point.x - body.position.x,
    y: sample.point.y - body.position.y,
    z: sample.point.z - body.position.z,
  };
  // body.right points to the kart's left (see env.ts), so a positive angle means "turn left".
  const angle = Math.atan2(dot(offset, body.right), dot(offset, body.forward));
  const steer = angle > options.deadzone ? 1 : angle < -options.deadzone ? 2 : 0;

  let throttle = 1;
  const sharpness = Math.abs(angle);
  if (speedKmh > options.brakeSpeedKmh && sharpness > options.brakeAngle) throttle = 2;
  else if (speedKmh > options.liftSpeedKmh && sharpness > options.liftAngle) throttle = 0;

  // Nitro: a press (key down after a tick with it up) when one is in stock, on a straight, not boosting.
  let boost = 0;
  if (options.useNitro && throttle === 1 && sharpness < 0.15 && kart.runtime.physicsState === 0 &&
      kart.runtime.speedSlots[0] === 6 && env.input.snapshot().forward === 1 && !lastBoostHeld.get(env))
    boost = 1;
  lastBoostHeld.set(env, boost === 1);
  return { steer, throttle, drift: 0, boost };
}
