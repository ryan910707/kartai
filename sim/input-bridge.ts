/**
 * The action → key press bridge. The code lives in KartSim's kartai folder
 * (client/src/kartai/replay-core.ts) so the in-game true replay drives the
 * kart with exactly the same code as training.
 */
export { InputBridge, ACTION_DIMS, NEUTRAL_ACTION, actionFromArray, actionState, actionFromState,
  type KartAction } from "../../KartSim/client/src/kartai/replay-core.ts";
