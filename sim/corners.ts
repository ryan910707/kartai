/**
 * Corner segmentation from the route centre line.
 *
 * The route is a chain of sections (each a polyline of frames). Sample it
 * every SAMPLE_M metres of lap distance, take the horizontal heading, and
 * call a stretch a corner where the heading turns faster than `minRate`
 * (averaged over `window` metres). Neighbouring stretches that turn the same
 * way are merged; stretches that turn less than `minTurnDeg` in total are
 * dropped.
 *
 * Lap distance = start of the kart's route section + its local distance, so
 * it is 0 at the start of section 0 and wraps at `lapLength`.
 *
 * Sign: `turn` > 0 is a left-hand corner (the same "left is positive"
 * convention as the observation, see env.ts).
 */
import type { TrackBundle, Vec3 } from "./load-track.ts";

export interface Corner {
  /** Lap distance (m) where the corner begins and ends; end may exceed lapLength when it wraps. */
  start: number;
  end: number;
  /** Signed total heading change in radians (> 0 = left-hand corner). */
  turn: number;
}

export interface CornerOptions {
  /** Averaging window for the heading rate (m). */
  window: number;
  /** Minimum heading rate to count as turning (degrees per metre). */
  minRateDegPerM: number;
  /** Minimum total heading change of a corner (degrees). */
  minTurnDeg: number;
  /** Merge same-direction stretches separated by less than this (m). */
  mergeGap: number;
}

export const DEFAULT_CORNER_OPTIONS: CornerOptions = {
  window: 20,
  minRateDegPerM: 0.6,
  minTurnDeg: 25,
  mergeGap: 15,
};

const SAMPLE_M = 2;

export interface CornerMap {
  corners: Corner[];
  lapLength: number;
  /** Start distance of each section along the lap. */
  sectionStart: number[];
  /** Horizontal heading (rad) every SAMPLE_M metres, for diagnostics. */
  headings: number[];
}

function lerp(a: Vec3, b: Vec3, t: number): Vec3 {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: a.z + (b.z - a.z) * t };
}

/** Point at `distance` along a section, spread over its frames by their own arc length. */
function pointInSection(frames: { position: Vec3 }[], length: number, distance: number): Vec3 {
  const segs: number[] = [];
  let total = 0;
  for (let i = 1; i < frames.length; i++) {
    const a = frames[i - 1]!.position, b = frames[i]!.position;
    const d = Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z);
    segs.push(d);
    total += d;
  }
  if (total === 0) return frames[0]!.position;
  let target = Math.max(0, Math.min(1, distance / length)) * total;
  for (let i = 0; i < segs.length; i++) {
    if (target <= segs[i]! || i === segs.length - 1)
      return lerp(frames[i]!.position, frames[i + 1]!.position, segs[i]! > 0 ? Math.min(1, target / segs[i]!) : 0);
    target -= segs[i]!;
  }
  return frames[frames.length - 1]!.position;
}

const wrapAngle = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

/**
 * `leftSign` makes left turns positive. Heading is atan2(x, z) of the travel
 * direction; in KartSim's world it grows on a left turn, so env.ts passes 1
 * (checked with sim/probe-route.ts: right-hand corners get right steering).
 */
export function findCorners(track: TrackBundle, leftSign: 1 | -1,
  options: CornerOptions = DEFAULT_CORNER_OPTIONS): CornerMap {
  const sectionStart: number[] = [];
  let acc = 0;
  for (const s of track.sections) { sectionStart.push(acc); acc += s.length; }
  const lapLength = acc;

  // Points every SAMPLE_M metres along the lap.
  const points: Vec3[] = [];
  for (let d = 0; d < lapLength; d += SAMPLE_M) {
    let s = sectionStart.findIndex((start, i) => d < start + track.sections[i]!.length);
    if (s < 0) s = track.sections.length - 1;
    const section = track.sections[s]!;
    points.push(pointInSection(section.frames, section.length, d - sectionStart[s]!));
  }
  const n = points.length;
  const headings = points.map((p, i) => {
    const q = points[(i + 1) % n]!;
    return Math.atan2(q.x - p.x, q.z - p.z);
  });
  // Unwrapped heading so differences over a window are direct.
  const unwrapped: number[] = [headings[0]!];
  for (let i = 1; i < n; i++) unwrapped.push(unwrapped[i - 1]! + wrapAngle(headings[i]! - headings[i - 1]!));
  // Heading gained over one full lap (about ±2π for a circuit).
  const totalLapTurn = unwrapped[n - 1]! + wrapAngle(headings[0]! - headings[n - 1]!) - unwrapped[0]!;
  const headingAt = (i: number) => {
    const k = Math.floor(i / n);
    return unwrapped[((i % n) + n) % n]! + k * totalLapTurn;
  };

  const half = Math.max(1, Math.round(options.window / SAMPLE_M / 2));
  const minRate = options.minRateDegPerM * Math.PI / 180;
  const rate = (i: number) => leftSign * (headingAt(i + half) - headingAt(i - half)) / (2 * half * SAMPLE_M);

  // Turning stretches as [startIndex, endIndex) with a sign; start the scan at a straight.
  let begin = 0;
  for (let i = 0; i < n; i++) if (Math.abs(rate(i)) < minRate) { begin = i; break; }
  const stretches: { a: number; b: number; sign: number }[] = [];
  let current: { a: number; b: number; sign: number } | undefined;
  for (let k = 0; k < n; k++) {
    const i = begin + k;
    const r = rate(i);
    const sign = Math.abs(r) >= minRate ? Math.sign(r) : 0;
    if (current && sign === current.sign) { current.b = i + 1; continue; }
    if (current) { stretches.push(current); current = undefined; }
    if (sign !== 0) current = { a: i, b: i + 1, sign };
  }
  if (current) stretches.push(current);

  // Merge same-direction stretches with a short gap.
  const gap = Math.round(options.mergeGap / SAMPLE_M);
  const merged: typeof stretches = [];
  for (const s of stretches) {
    const last = merged[merged.length - 1];
    if (last && last.sign === s.sign && s.a - last.b <= gap) last.b = s.b;
    else merged.push({ ...s });
  }

  const corners: Corner[] = [];
  for (const s of merged) {
    const turn = leftSign * (headingAt(s.b) - headingAt(s.a));
    if (Math.abs(turn) * 180 / Math.PI < options.minTurnDeg) continue;
    const start = s.a * SAMPLE_M % lapLength;
    corners.push({ start, end: start + (s.b - s.a) * SAMPLE_M, turn });
  }
  corners.sort((a, b) => a.start - b.start);
  return { corners, lapLength, sectionStart, headings };
}

/** Lap distance (m) of a route state (`section` + `localDistance`). */
export function lapDistance(map: CornerMap, route: { section: number; localDistance: number }): number {
  const d = (map.sectionStart[route.section] ?? 0) + route.localDistance;
  return ((d % map.lapLength) + map.lapLength) % map.lapLength;
}

/** Index of the corner containing lap distance `d` (with `before` metres of lead-in and `after` of lead-out), or -1. */
export function cornerAt(map: CornerMap, d: number, before = 0, after = 0): number {
  for (let i = 0; i < map.corners.length; i++) {
    const c = map.corners[i]!;
    for (const x of [d, d + map.lapLength]) if (x >= c.start - before && x < c.end + after) return i;
  }
  return -1;
}

/** The next corner whose start is ahead of `d` (or the one we are in), and the distance to its start. */
export function nextCorner(map: CornerMap, d: number): { index: number; distance: number } {
  let best = { index: -1, distance: Infinity };
  map.corners.forEach((c, i) => {
    let ahead = c.start - d;
    if (ahead < 0) ahead += map.lapLength;
    if (ahead < best.distance) best = { index: i, distance: ahead };
  });
  return best;
}
