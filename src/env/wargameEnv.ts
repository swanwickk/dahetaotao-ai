/**
 * Abstract Hex-and-Counter Wargame Environment Interface
 *
 * All AI architecture, feature extraction, 3-ply lookahead search, and
 * self-play reinforcement learning modules in this repository depend ONLY
 * on this abstract interface. No copyrighted board game map data, unit OOB
 * ratings, CRT tables, or playable game clients are included.
 */

export type Faction = 'RED' | 'BLUE';

export interface HexCoord {
  col: number; // 1-based column
  row: number; // 1-based row
}

export interface AbstractUnit {
  id: string;
  faction: Faction;
  hexId: string | null;
  eliminated: boolean;
  onReinforceTrack: boolean;
  damaged: boolean;
  disordered: boolean;
  movedThisPhase: boolean;
  remainingMp: number;
  baseMove: number;
  combatStrength: number;
  /** Signed VP impact on elimination (e.g., negative if RED loses VP, positive if RED gains VP). */
  vpOnElimination: number;
  countsTowardStacking: boolean;
  isArmor?: boolean;
  isSupportUnit?: boolean;
  isStaticGarrison?: boolean;
  hasDefensiveOrder?: boolean;
}

export interface ReachableHex {
  hexId: string;
  cost: number;
  isRail?: boolean;
}

export interface ScenarioMeta {
  mapCols: number;
  mapRows: number;
  maxTurn: number;
  /** Key victory-point city hex IDs (supplied externally by the user's engine). */
  keyCityHexIds: readonly string[];
  /** Primary opening objective city hex ID (optional, e.g. for early-turn encirclement features). */
  primaryObjectiveHexId?: string;
  /** Optional unit IDs that behave as static initial garrisons during opening turns. */
  initialGarrisonIds?: readonly string[];
  /** Optional total unit counts for feature normalization. */
  totalRedUnits: number;
  totalBlueUnits: number;
}

export interface WargameEnv<TState> {
  getScenarioMeta(): ScenarioMeta;

  // Map geometry & topology
  parseHexCoord(hexId: string): HexCoord;
  hexDistance(a: string, b: string): number;
  getNeighbors(hexId: string): readonly string[];
  isUrbanHex(hexId: string): boolean;
  isCityHex(hexId: string): boolean;

  // State queries
  getTurn(state: TState): number;
  getPhaseName(state: TState): string;
  isImmediateAdjustPhase(state: TState): boolean;
  getUnits(state: TState): readonly AbstractUnit[];
  getUnitById(state: TState, unitId: string): AbstractUnit | undefined;
  getUnitsAtHex(state: TState, hexId: string, faction?: Faction): readonly AbstractUnit[];
  getRedControlledCities(state: TState): readonly string[];
  computeLiveScore(state: TState): number;

  // Rulebook pathfinding & ZOC (must reflect true terrain/river/ZOC/rail rules)
  isInEnemyZoc(state: TState, hexId: string, faction: Faction): boolean;
  getReachableHexes(
    state: TState,
    unitId: string,
    override?: {
      phaseKind?: 'ADJUST' | 'MAIN_MOVE' | 'SECOND_MOVE';
      overrideMp?: number;
      ignoreMovedFlag?: boolean;
    }
  ): Map<string, ReachableHex>;

  // Lightweight state mutation hook for search lookahead (caller restores in reverse order)
  cloneForSim(state: TState): TState;
  simMoveUnit(state: TState, unitId: string, toHexId: string): void;
}
