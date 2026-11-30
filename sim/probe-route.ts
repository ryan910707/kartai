// Print the detected corners and check the left sign with the scripted driver.
import { loadTrack } from "./load-track.ts";
import { findCorners, lapDistance, cornerAt } from "./corners.ts";
import { KartEnv } from "./env.ts";
import { scriptedAction } from "./scripted-driver.ts";
const t = await loadTrack(process.argv[2] ?? "village_I04");
const map = findCorners(t, 1);
for (const c of map.corners) console.log(c.start.toFixed(0), c.end.toFixed(0), (c.turn * 180 / Math.PI).toFixed(0));
const env = new KartEnv(t, { officialStartProbability: 1 });
env.reset({ official: true });
const votes = map.corners.map(() => ({ left: 0, right: 0 }));
for (let i = 0; i < 4000; i++) {
  const a = scriptedAction(env);
  const r = env.step(a);
  const route = env.world.getRouteState(env.kart);
  const c = cornerAt(map, lapDistance(map, route));
  if (c >= 0) { if (a.steer === 1) votes[c]!.left++; if (a.steer === 2) votes[c]!.right++; }
  if (r.terminated || r.truncated) { console.log("end", r.info.endReason, r.info.raceTimeMs); break; }
}
console.log(votes.map((v, i) => `${i}:${(map.corners[i]!.turn > 0 ? "L" : "R")} L${v.left} R${v.right}`).join("  "));
