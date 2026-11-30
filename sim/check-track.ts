/**
 * Report whether tracks can be trained headlessly. Prints one JSON line per track:
 *   {"track":"village_I04","ok":true,"laps":3,"lapLength":1667,"sections":25}
 *   {"track":"x","ok":false,"error":"…"}
 * Also prints {"obsSize":48} first so callers know the current observation size.
 *
 *   npm run sim -- ../../kartai/sim/check-track.ts village_I04 village_R01
 */
import { loadTrack } from "./load-track.ts";
import { OBS_SIZE } from "./env.ts";

console.log(JSON.stringify({ obsSize: OBS_SIZE }));
for (const trackId of process.argv.slice(2)) {
  try {
    const track = await loadTrack(trackId);
    console.log(JSON.stringify({
      track: trackId, ok: true, laps: track.laps,
      lapLength: Math.round(track.lapLength), sections: track.sections.length,
    }));
  } catch (error) {
    console.log(JSON.stringify({ track: trackId, ok: false,
      error: error instanceof Error ? error.message : String(error) }));
  }
}
