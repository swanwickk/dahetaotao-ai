import type { AbstractUnit, Faction, WargameEnv } from '../env/wargameEnv';

/**
 * 100% Symmetric Multi-Unit Joint Phase Planner (v9.0)
 *
 * Replaces sequential per-unit greedy movement with joint multi-arm phase planning:
 *   1. Generates diverse complete-phase candidate arms (Primary Neural, Vulnerable Rescue,
 *      Focus Encirclement, Open-Interior Anti-Bottle-Trap);
 *   2. Evaluates each complete phase via a symmetric phase-end evaluator (own expected combat +
 *      dual-style opponent counter-turn minimax rollout + post-counter pocket risk);
 *   3. Refines Top-K highest-risk units via 1-pass Credit-Assignment Coordinate Ascent;
 *   4. Executes planned moves with deadlock-free vacating & critical-escape priority ordering.
 */

export type JointArmKind = 'primary' | 'rescue' | 'focus' | 'open_interior';

export interface JointPhasePlan {
  readonly turn: number;
  readonly faction: Faction;
  /** unitId -> planned destination hexId (absent means hold current hex). */
  readonly targets: Map<string, string>;
  readonly plannedScore: number;
  readonly chosenArm: JointArmKind;
}

export interface JointPhaseEvalResult {
  readonly score: number;
  /** Optional per-unit counter-turn loss attribution for Coordinate Ascent credit assignment. */
  readonly unitRisk?: ReadonlyMap<string, number>;
}

export interface JointPlannerCallbacks<TState> {
  /** Evaluates a single unit's candidate hex (value + policy prior). */
  evalUnitCandidate(state: TState, unit: AbstractUnit, candHex: string, faction: Faction): number;
  /** Evaluates the complete joint board after all friendly units in the phase have moved. */
  evalPhaseEnd(origState: TState, afterOwnMoveState: TState, faction: Faction): JointPhaseEvalResult;
  /** Optional focus enemy hex (e.g., isolated high-value target or objective) for the focus arm. */
  focusTargetHex?: string | null;
  /** Optional current score lead from `faction`'s perspective (enables open-interior arm when leading). */
  scoreLead?: number;
}

function borderXY<TState>(env: WargameEnv<TState>, hexId: string): [number, number] {
  const { mapCols, mapRows } = env.getScenarioMeta();
  const { col, row } = env.parseHexCoord(hexId);
  return [Math.min(col - 1, mapCols - col), Math.min(row - 1, mapRows - row)];
}

function minEnemyDist<TState>(env: WargameEnv<TState>, state: TState, hexId: string, enemy: Faction): number {
  let best = 99;
  for (const u of env.getUnits(state)) {
    if (!u.eliminated && u.hexId && u.faction === enemy) {
      const d = env.hexDistance(hexId, u.hexId);
      if (d < best) best = d;
    }
  }
  return best;
}

function buildArm<TState>(
  env: WargameEnv<TState>,
  state: TState,
  faction: Faction,
  movableIds: readonly string[],
  kind: JointArmKind,
  cb: JointPlannerCallbacks<TState>,
): { sim: TState; targets: Map<string, string> } {
  const enemy: Faction = faction === 'RED' ? 'BLUE' : 'RED';
  const sim = env.cloneForSim(state);
  const targets = new Map<string, string>();

  const ordered = [...movableIds].sort((a, b) => {
    const ua = env.getUnitById(sim, a)!;
    const ub = env.getUnitById(sim, b)!;
    if (kind === 'rescue' || kind === 'open_interior') {
      const va = ua.damaged || ua.disordered ? 1 : 0;
      const vb = ub.damaged || ub.disordered ? 1 : 0;
      if (va !== vb) return vb - va;
    }
    return ub.combatStrength - ua.combatStrength;
  });

  for (const uid of ordered) {
    const u = env.getUnitById(sim, uid);
    if (!u || u.eliminated || !u.hexId) continue;
    const curHex = u.hexId;
    const reach = env.getReachableHexes(sim, uid);
    if (reach.size === 0) continue;

    const cands = [curHex, ...[...reach.keys()].filter((h) => h !== curHex)];
    let bestH = curHex;
    let bestSc = -Infinity;
    const isVuln = u.damaged || u.disordered;
    const vpAbs = Math.abs(u.vpOnElimination);

    for (const h of cands) {
      let sc = cb.evalUnitCandidate(sim, u, h, faction);
      const [bx, by] = borderXY(env, h);
      const bd = Math.min(bx, by);
      const csum = bx + by;
      const inEzoc = env.isInEnemyZoc(sim, h, faction);

      if (kind === 'rescue' && isVuln && vpAbs > 0) {
        if (inEzoc) sc -= 0.45;
        if (bd >= 2) sc += 0.35;
        sc += Math.min(7, minEnemyDist(env, sim, h, enemy)) * 0.16;
      } else if (kind === 'focus' && cb.focusTargetHex) {
        if (isVuln && vpAbs > 0) {
          if (inEzoc) sc -= 0.35;
        } else {
          const df = env.hexDistance(h, cb.focusTargetHex);
          if (df === 1 && (bd >= 1 || env.isCityHex(h))) sc += 0.55;
          else if (df === 2 && bd >= 1) sc += 0.2;
        }
      } else if (kind === 'open_interior' && vpAbs > 0) {
        if (inEzoc) sc -= 0.55;
        sc += Math.min(7, minEnemyDist(env, sim, h, enemy)) * 0.22;
        if (!env.isCityHex(h)) {
          if (bd === 0) sc -= 3.5;
          else if (csum <= 4) sc -= 1.8;
          else if (bd === 1) sc -= 0.8;
          else sc += Math.min(5, bd) * 0.25;
        }
      }

      if (sc > bestSc) {
        bestSc = sc;
        bestH = h;
      }
    }

    if (bestH !== curHex) {
      targets.set(uid, bestH);
      env.simMoveUnit(sim, uid, bestH);
    }
  }

  return { sim, targets };
}

/**
 * Plans an entire movement phase jointly across all movable units of `faction`.
 */
export function planJointPhaseSymmetric<TState>(
  env: WargameEnv<TState>,
  state: TState,
  faction: Faction,
  movableIds: readonly string[],
  cb: JointPlannerCallbacks<TState>,
): JointPhasePlan {
  const turn = env.getTurn(state);
  const enemy: Faction = faction === 'RED' ? 'BLUE' : 'RED';
  const anyVuln = movableIds.some((id) => {
    const u = env.getUnitById(state, id);
    return Boolean(u && (u.damaged || u.disordered));
  });

  const arms: JointArmKind[] = ['primary'];
  if (anyVuln) arms.push('rescue');
  if (cb.focusTargetHex) arms.push('focus');
  if (turn >= 3 && (cb.scoreLead ?? 0) >= 1) arms.push('open_interior');

  let bestSim = env.cloneForSim(state);
  let bestTargets = new Map<string, string>();
  let bestScore = -Infinity;
  let bestArm: JointArmKind = 'primary';
  let bestRisk: ReadonlyMap<string, number> = new Map();

  for (const kind of arms) {
    const built = buildArm(env, state, faction, movableIds, kind, cb);
    const ev = cb.evalPhaseEnd(state, built.sim, faction);
    if (ev.score > bestScore) {
      bestScore = ev.score;
      bestSim = built.sim;
      bestTargets = built.targets;
      bestArm = kind;
      bestRisk = ev.unitRisk ?? new Map();
    }
  }

  // 1-pass Credit-Assignment Coordinate Ascent on Top-3 highest-risk units
  const caOrder = [...movableIds]
    .map((uid) => {
      const u = env.getUnitById(state, uid);
      const baseRisk = bestRisk.get(uid) ?? 0;
      const vulnBoost = u && (u.damaged || u.disordered) ? 0.4 : 0;
      return { uid, risk: baseRisk + vulnBoost };
    })
    .filter((x) => x.risk > 0.05)
    .sort((a, b) => b.risk - a.risk)
    .slice(0, 3);

  for (const { uid } of caOrder) {
    const origU = env.getUnitById(state, uid);
    if (!origU || !origU.hexId) continue;
    const origHex = origU.hexId;
    const reach = env.getReachableHexes(state, uid);
    const curPlanned = bestTargets.get(uid) ?? origHex;

    const alts = [...reach.keys()]
      .filter((h) => h !== curPlanned)
      .map((h) => {
        const [bx, by] = borderXY(env, h);
        const bd = Math.min(bx, by);
        const med = Math.min(7, minEnemyDist(env, bestSim, h, enemy));
        let s = med * 1.5 - (env.isInEnemyZoc(bestSim, h, faction) ? 3.5 : 0);
        if (!env.isCityHex(h) && bd === 0) s -= 8;
        else if (!env.isCityHex(h) && bx + by <= 4) s -= 4;
        else s += bd * 0.7;
        return { h, s };
      })
      .sort((a, b) => b.s - a.s)
      .slice(0, 3);

    for (const alt of alts) {
      const candSim = env.cloneForSim(bestSim);
      env.simMoveUnit(candSim, uid, alt.h);
      const ev = cb.evalPhaseEnd(state, candSim, faction);
      if (ev.score > bestScore + 1e-4) {
        bestScore = ev.score;
        bestSim = candSim;
        bestRisk = ev.unitRisk ?? bestRisk;
        if (alt.h === origHex) bestTargets.delete(uid);
        else bestTargets.set(uid, alt.h);
      }
    }
  }

  return {
    turn,
    faction,
    targets: bestTargets,
    plannedScore: bestScore,
    chosenArm: bestArm,
  };
}

/**
 * Selects the next unit move to execute from a `JointPhasePlan`, prioritizing:
 *   1. Critically trapped vulnerable units (urgency >= 5: edge + enemy ZOC + <=1 escape)
 *   2. Units vacating hexes needed by other planned moves (prevents swap/stacking deadlocks)
 *   3. Remaining units by urgency & combat strength
 */
export function selectNextJointPlanMove<TState>(
  env: WargameEnv<TState>,
  state: TState,
  faction: Faction,
  plan: JointPhasePlan,
  urgencyFn: (u: AbstractUnit) => number,
): { unitId: string; toHex: string } | null {
  const movable = env.getUnits(state).filter((u) => !u.eliminated && u.hexId && u.faction === faction && !u.movedThisPhase);
  const neededHexes = new Set<string>();
  for (const u of movable) {
    const th = plan.targets.get(u.id);
    if (th && u.hexId && th !== u.hexId) neededHexes.add(th);
  }

  let best: { unitId: string; toHex: string } | null = null;
  let bestPri = -Infinity;

  for (const u of movable) {
    const th = plan.targets.get(u.id);
    if (!th || !u.hexId || th === u.hexId) continue;
    const reach = env.getReachableHexes(state, u.id);
    if (!reach.has(th)) continue;
    const vacates = neededHexes.has(u.hexId) ? 100 : 0;
    const urg = urgencyFn(u);
    const pri = (urg >= 5 ? 300 : urg >= 4 ? 150 : 0) + vacates + urg * 10 + u.combatStrength;
    if (pri > bestPri) {
      bestPri = pri;
      best = { unitId: u.id, toHex: th };
    }
  }

  return best;
}
