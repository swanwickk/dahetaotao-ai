import type { AbstractUnit, Faction, WargameEnv } from '../env/wargameEnv';

/**
 * Real-Rule 3-Ply Lookahead Search (V4.1 Architecture)
 *
 * Replaces heuristic straight-line enemy estimation with authentic rulebook
 * pathfinding lookahead:
 *   Ply-1   : Policy-head shortlist + 1 open-interior diversity candidate
 *   Ply-2   : Real enemy legal reachability (terrain/river/ZOC/rail) simulating
 *             empty VP city recapture + up to 2..3 high-threat encircling units
 *   Ply-2.5 : Post-counter zero-safe-retreat encirclement check
 *   Ply-3   : Post-combat disordered (MP-1) escape mobility into safe interior
 *             hexes (borderDist >= 2) + 4-border symmetric pocket lookahead
 */

export interface LookaheadConfig {
  shortlistTopK?: number;
  maxSimEnemiesAdjust?: number;
  maxSimEnemiesFull?: number;
  counterWeightAdjust?: number;
  counterWeightFull?: number;
  /**
   * V4.2 Exact Final-Turn Horizon: set true when the active faction is taking
   * the final turn/phase of the game with ZERO enemy phases remaining before game over
   * (eliminates phantom next-turn counterattack and escape penalties).
   */
  noEnemyTurnLeft?: boolean;
  /**
   * V4.5 Real-Pathfinder Road/Rail Dash Extension: returns true if an enemy unit
   * can travel at reduced road/rail MP cost, widening the Ply-2 candidate scan
   * from `baseMove + 2` to `baseMove + 4` while still validating exact legal reach
   * via `env.getReachableHexes` (zero straight-line false positives).
   */
  canUseRoadDash?: (unit: AbstractUnit) => boolean;
}

export interface EvaluatedCandidate {
  hexId: string;
  isStaying: boolean;
  ply1Score: number;
  nnCounterDelta: number;
  ply3TrapPenalty: number;
  combinedScore: number;
  simEnemiesMoved: number;
  safeInteriorNext: number;
}

export interface LookaheadResult {
  bestHex: string | null; // null = stay in place
  bestScore: number;
  candidates: EvaluatedCandidate[];
}

function borderDist(col: number, row: number, mapCols: number, mapRows: number): number {
  return Math.min(col - 1, mapCols - col, row - 1, mapRows - row);
}

export function searchBestMove3Ply<TState>(
  env: WargameEnv<TState>,
  state: TState,
  unit: AbstractUnit,
  reachableHexes: readonly string[],
  evaluatePly1: (simState: TState, candHex: string, isStaying: boolean) => number,
  evaluateValueForFaction: (simState: TState, faction: Faction) => number,
  cfg: LookaheadConfig = {}
): LookaheadResult {
  const curHex = unit.hexId!;
  const faction = unit.faction;
  const enemy: Faction = faction === 'RED' ? 'BLUE' : 'RED';
  const meta = env.getScenarioMeta();
  const turn = env.getTurn(state);
  const isImmediateAdjustOnly = env.isImmediateAdjustPhase(state);

  const topK = cfg.shortlistTopK ?? 4;
  const maxSimEnemies = isImmediateAdjustOnly ? (cfg.maxSimEnemiesAdjust ?? 2) : (cfg.maxSimEnemiesFull ?? 3);
  const counterWeight = isImmediateAdjustOnly ? (cfg.counterWeightAdjust ?? 0.14) : (cfg.counterWeightFull ?? 0.30);
  const noEnemyTurnLeft = Boolean(cfg.noEnemyTurnLeft);

  // Step 1: Score staying + all candidate reachable hexes at Ply-1
  const ply1List: { hexId: string; isStaying: boolean; s1: number }[] = [];
  const staySim = env.cloneForSim(state);
  ply1List.push({ hexId: curHex, isStaying: true, s1: evaluatePly1(staySim, curHex, true) });

  for (let i = 0; i < reachableHexes.length; i++) {
    const h = reachableHexes[i];
    if (h === curHex) continue;
    const sim = env.cloneForSim(state);
    env.simMoveUnit(sim, unit.id, h);
    ply1List.push({ hexId: h, isStaying: false, s1: evaluatePly1(sim, h, false) });
  }

  // Build shortlist: curHex + Top-K + 1 open-interior diversity hex (breaks policy pruning blind spots)
  const sortedMoves = ply1List.slice(1).sort((a, b) => b.s1 - a.s1);
  const shortlist = [ply1List[0], ...sortedMoves.slice(0, topK)];
  const inShortlist = new Set(shortlist.map((x) => x.hexId));

  if (turn >= 2 && Math.abs(unit.vpOnElimination) > 0) {
    const fPos = env.parseHexCoord(curHex);
    let bestFlank: { hexId: string; isStaying: boolean; s1: number } | null = null;
    for (let i = topK; i < sortedMoves.length; i++) {
      const cand = sortedMoves[i];
      if (inShortlist.has(cand.hexId)) continue;
      if (env.isInEnemyZoc(state, cand.hexId, faction)) continue;
      const cPos = env.parseHexCoord(cand.hexId);
      const bDist = borderDist(cPos.col, cPos.row, meta.mapCols, meta.mapRows);
      if (bDist >= 3 && Math.abs(cPos.col - fPos.col) >= 2) {
        bestFlank = cand;
        break;
      }
    }
    if (bestFlank) shortlist.push(bestFlank);
  }

  const garrisonSet = new Set(meta.initialGarrisonIds ?? []);
  const results: EvaluatedCandidate[] = [];
  let bestScore = -Infinity;
  let bestHex: string | null = null;

  for (let idx = 0; idx < shortlist.length; idx++) {
    const { hexId: candHex, isStaying, s1 } = shortlist[idx];
    const sim = env.cloneForSim(state);
    if (!isStaying) env.simMoveUnit(sim, unit.id, candHex);

    const v0 = noEnemyTurnLeft ? 0 : evaluateValueForFaction(sim, faction);
    const movedEnemyIds = new Set<string>();
    let movedCount = 0;
    const allUnitsSim = env.getUnits(sim);
    const candNbs = env.getNeighbors(candHex);

    const getEnemyReach = (o: AbstractUnit) => {
      const mp = isImmediateAdjustOnly ? 1 : o.disordered ? Math.max(1, o.baseMove - 1) : o.baseMove;
      return env.getReachableHexes(sim, o.id, {
        phaseKind: isImmediateAdjustOnly ? 'ADJUST' : 'MAIN_MOVE',
        overrideMp: mp,
        ignoreMovedFlag: true,
      });
    };

    // Ply-2A: Opportunistic enemy recapture of undefended friendly VP cities (skipped when no enemy turn remains)
    const redCities = new Set(env.getRedControlledCities(sim));
    for (let ci = 0; !noEnemyTurnLeft && ci < meta.keyCityHexIds.length; ci++) {
      const cid = meta.keyCityHexIds[ci];
      const mine = faction === 'RED' ? redCities.has(cid) : !redCities.has(cid);
      if (!mine) continue;
      if (env.getUnitsAtHex(sim, cid, faction).length > 0) continue;
      if (env.getUnitsAtHex(sim, cid, enemy).length > 0) continue;
      let bestCaptor: AbstractUnit | null = null;
      let bestCapD = 99;
      for (let m = 0; m < allUnitsSim.length; m++) {
        const o = allUnitsSim[m];
        if (o.eliminated || !o.hexId || movedEnemyIds.has(o.id) || o.faction !== enemy) continue;
        if (turn <= 2 && o.isStaticGarrison && garrisonSet.has(o.id)) continue;
        const d = env.hexDistance(o.hexId, cid);
        const maxD = isImmediateAdjustOnly ? 2 : o.baseMove + 2;
        if (d >= 1 && d <= maxD && d < bestCapD && getEnemyReach(o).has(cid)) {
          bestCapD = d;
          bestCaptor = o;
        }
      }
      if (bestCaptor) {
        env.simMoveUnit(sim, bestCaptor.id, cid);
        movedEnemyIds.add(bestCaptor.id);
        movedCount++;
      }
    }

    // Ply-2B: Up to 2..3 high-threat enemies move via REAL pathfinding to seal candHex escapes
    const threatEnemies: { o: AbstractUnit; pri: number }[] = [];
    for (let m = 0; !noEnemyTurnLeft && m < allUnitsSim.length; m++) {
      const o = allUnitsSim[m];
      if (o.eliminated || !o.hexId || movedEnemyIds.has(o.id) || o.faction !== enemy) continue;
      if (turn <= 2 && o.isStaticGarrison && garrisonSet.has(o.id)) continue;
      if (o.combatStrength < 2) continue;
      const d = env.hexDistance(candHex, o.hexId);
      const roadExt = !isImmediateAdjustOnly && cfg.canUseRoadDash?.(o) ? 4 : 2;
      const maxD = isImmediateAdjustOnly ? 2 : o.baseMove + roadExt;
      if (d >= 2 && d <= maxD) {
        threatEnemies.push({ o, pri: o.combatStrength * 2.2 + (o.isArmor ? 2.5 : 0) - d * 1.4 });
      }
    }
    threatEnemies.sort((a, b) => b.pri - a.pri);

    let placed = 0;
    for (let ti = 0; ti < threatEnemies.length && placed < maxSimEnemies && ti < 5; ti++) {
      const { o } = threatEnemies[ti];
      const eReach = getEnemyReach(o);
      if (eReach.size === 0) continue;
      let bestNb: string | null = null;
      let bestNbSc = -Infinity;
      for (let ni = 0; ni < candNbs.length; ni++) {
        const nb = candNbs[ni];
        const info = eReach.get(nb);
        if (!info) continue;
        const isEmpty = env.getUnitsAtHex(sim, nb, enemy).length === 0;
        const sealsSafeEscape = isEmpty && !env.isInEnemyZoc(sim, nb, faction);
        const sc = (isEmpty ? 10 : 3) + (sealsSafeEscape ? 8 : 0) - info.cost * 0.4;
        if (sc > bestNbSc) {
          bestNbSc = sc;
          bestNb = nb;
        }
      }
      if (bestNb) {
        env.simMoveUnit(sim, o.id, bestNb);
        movedEnemyIds.add(o.id);
        movedCount++;
        placed++;
      }
    }

    const vAfter = movedCount > 0 ? evaluateValueForFaction(sim, faction) : v0;
    const nnCounterDelta = Math.min(0, vAfter - v0);

    // Ply-2.5 (Zero-Retreat Encirclement) & Ply-3 (Post-Combat Disordered Escape Space + 4-Border Pocket)
    // V4.5: Also activate Ply-2.5/Ply-3 during immediate-adjust phases for already damaged/disordered VP units
    // so wounded units verify their follow-up escape mobility after opponent adjustment.
    let ply3TrapPenalty = 0;
    let safeInteriorNext = 6;
    if (
      !noEnemyTurnLeft &&
      (!isImmediateAdjustOnly || unit.damaged || unit.disordered) &&
      turn >= 2 &&
      Math.abs(unit.vpOnElimination) > 0 &&
      !env.isCityHex(candHex)
    ) {
      let adjEnemyStr = 0;
      let safeRetreatNbs = 0;
      for (let ni = 0; ni < candNbs.length; ni++) {
        const nb = candNbs[ni];
        const eList = env.getUnitsAtHex(sim, nb, enemy);
        if (eList.length > 0) {
          for (let ei = 0; ei < eList.length; ei++) adjEnemyStr += eList[ei].combatStrength;
        } else if (!env.isInEnemyZoc(sim, nb, faction)) {
          safeRetreatNbs++;
        }
      }
      const myFriends = env.getUnitsAtHex(sim, candHex, faction);
      let myStackStr = 0;
      for (let fi = 0; fi < myFriends.length; fi++) myStackStr += myFriends[fi].combatStrength;

      // Ply-2.5: Zero safe retreat hex under credible enemy attack (still active on final turn if enemy acts next)
      if (adjEnemyStr >= myStackStr * 1.15 && safeRetreatNbs === 0) {
        const ratioScale = adjEnemyStr >= myStackStr * 2.0 ? 1.0 : 0.55;
        ply3TrapPenalty += (unit.damaged || unit.disordered ? 0.28 : 0.16) * ratioScale;
      }

      // Ply-3: Next-turn escape space & 2-turn border pocket ONLY apply when a follow-up move exists
      if (turn < meta.maxTurn || isImmediateAdjustOnly) {
        const inPostEzoc = env.isInEnemyZoc(sim, candHex, faction);
        let nextMp = unit.disordered ? Math.max(1, unit.baseMove - 1) : unit.baseMove;
        if (adjEnemyStr >= myStackStr * 0.9 && !unit.disordered) nextMp = Math.max(1, nextMp - 1);
        const myNextReach = env.getReachableHexes(sim, unit.id, {
          phaseKind: 'MAIN_MOVE',
          overrideMp: nextMp,
          ignoreMovedFlag: true,
        });

        const cap = inPostEzoc ? 4 : 6;
        safeInteriorNext = 0;
        for (const nh of myNextReach.keys()) {
          if (env.isInEnemyZoc(sim, nh, faction)) continue;
          const nPos = env.parseHexCoord(nh);
          if (borderDist(nPos.col, nPos.row, meta.mapCols, meta.mapRows) >= 2) {
            safeInteriorNext++;
            if (safeInteriorNext >= cap) break;
          }
        }
        if (safeInteriorNext < cap) {
          const trapFrac = 1 - safeInteriorNext / cap;
          ply3TrapPenalty += trapFrac * trapFrac * (unit.damaged || unit.disordered ? 0.36 : 0.20);
        }

        // 4-Border symmetric 2-turn pocket lookahead
        if (turn >= 3) {
          const cPos = env.parseHexCoord(candHex);
          const cBorder = borderDist(cPos.col, cPos.row, meta.mapCols, meta.mapRows);
          if (cBorder <= 1) {
            let pinningEnemies = 0;
            const postUnits = env.getUnits(sim);
            for (let ei = 0; ei < postUnits.length; ei++) {
              const o = postUnits[ei];
              if (o.eliminated || !o.hexId || o.faction !== enemy || o.combatStrength < 3) continue;
              if (env.hexDistance(candHex, o.hexId) <= 5) {
                const oPos = env.parseHexCoord(o.hexId);
                if (borderDist(oPos.col, oPos.row, meta.mapCols, meta.mapRows) > cBorder) pinningEnemies++;
              }
            }
            if (unit.damaged || unit.disordered) {
              if (pinningEnemies >= 1) ply3TrapPenalty += 0.28;
            } else if (pinningEnemies >= 2 && adjEnemyStr === 0) {
              ply3TrapPenalty += cBorder === 0 ? 0.22 : 0.14;
            }
          }
        }
      }
    }

    const combined = s1 + counterWeight * nnCounterDelta - ply3TrapPenalty;
    results.push({
      hexId: candHex,
      isStaying,
      ply1Score: s1,
      nnCounterDelta,
      ply3TrapPenalty,
      combinedScore: combined,
      simEnemiesMoved: movedCount,
      safeInteriorNext,
    });
    if (combined > bestScore) {
      bestScore = combined;
      bestHex = isStaying ? null : candHex;
    }
  }

  return { bestHex, bestScore, candidates: results };
}
