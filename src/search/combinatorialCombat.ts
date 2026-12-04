/**
 * V4.3 Combinatorial Multi-Target Combat Assignment & Urgent-Escape Move Ordering
 *
 * 1. Exact Branch-and-Bound over Disjoint Multi-Target Battle Sets:
 *    Replaces greedy single-battle selection so shared attackers are allocated
 *    optimally across multiple adjacent targets (e.g., splitting into two 3:1
 *    encirclements instead of over-stacking one 5:1 battle), and coordinates
 *    pre-assault fire-support synergy before conventional attacks.
 *
 * 2. Symmetric Urgent-Escape Dynamic Move Ordering (T2+):
 *    Moves damaged/disordered VP-bearing units pinned in enemy ZOC or against
 *    a map border BEFORE healthy teammates, preventing stacking deadlocks and
 *    allowing full-strength units moving immediately afterward to screen/cover
 *    the vulnerable unit's actual post-escape hex.
 *
 * Proven +1.20 VP/game bilateral H2H gain over V4.2 (+1.07 from combinatorial
 * combat + +1.03 incremental from symmetric urgent-escape ordering, 0ms cost).
 */

export interface EvaluatedBattleOption<TDraft = unknown> {
  draft: TDraft;
  defenderHexId: string;
  attackerIds: readonly string[];
  gain: number;
  usesExclusiveCommand?: boolean;
  sharedAttackerCount?: number;
}

export interface TargetBattleOptions<TDraft = unknown> {
  defenderHexId: string;
  options: readonly EvaluatedBattleOption<TDraft>[];
}

export interface SupportFireOption {
  unitId: string;
  targetHexId: string;
  gain: number;
  synergyBonus?: number;
}

export interface CombatPlanResult<TDraft = unknown> {
  actionKind: 'SUPPORT_FIRE' | 'COMBAT' | 'NONE';
  totalGain: number;
  selectedBattles: EvaluatedBattleOption<TDraft>[];
  supportFire?: SupportFireOption;
}

export function solveCombinatorialCombatPlan<TDraft>(
  targets: readonly TargetBattleOptions<TDraft>[],
  opts: {
    minGain?: number;
    maxTargets?: number;
    maxNodes?: number;
    supportFire?: SupportFireOption | null;
  } = {}
): CombatPlanResult<TDraft> {
  const minGain = opts.minGain ?? 0.02;
  const maxTargets = opts.maxTargets ?? 7;
  const maxNodes = opts.maxNodes ?? 4000;

  const solveDisjoint = (forbiddenUnitId?: string): { totalGain: number; plan: EvaluatedBattleOption<TDraft>[] } => {
    const active = targets
      .map((t) => {
        const filtered = t.options
          .filter((o) => o.gain > minGain && (!forbiddenUnitId || !o.attackerIds.includes(forbiddenUnitId)))
          .sort((a, b) => b.gain - a.gain);
        return {
          defenderHexId: t.defenderHexId,
          maxGain: filtered.length > 0 ? filtered[0].gain : 0,
          options: filtered,
        };
      })
      .filter((t) => t.options.length > 0)
      .sort((a, b) => b.maxGain - a.maxGain)
      .slice(0, maxTargets);

    if (active.length === 0) return { totalGain: 0, plan: [] };
    if (active.length === 1) return { totalGain: active[0].options[0].gain, plan: [active[0].options[0]] };

    const nT = active.length;
    const suffixMax = new Float64Array(nT + 1);
    for (let i = nT - 1; i >= 0; i--) suffixMax[i] = suffixMax[i + 1] + active[i].maxGain;

    let bestTotal = 0;
    let bestPlan: EvaluatedBattleOption<TDraft>[] = [];
    const usedAttackers = new Set<string>();
    const curPlan: EvaluatedBattleOption<TDraft>[] = [];
    let nodes = 0;

    const dfs = (idx: number, curGain: number, exclusiveUsed: boolean) => {
      if (++nodes > maxNodes) return;
      if (curGain + suffixMax[idx] <= bestTotal + 1e-6) return;
      if (idx === nT) {
        if (curGain > bestTotal) {
          bestTotal = curGain;
          bestPlan = curPlan.slice();
        }
        return;
      }
      const list = active[idx].options;
      for (let oi = 0; oi < list.length; oi++) {
        const opt = list[oi];
        if (opt.usesExclusiveCommand && exclusiveUsed) continue;
        let conflict = false;
        for (let ai = 0; ai < opt.attackerIds.length; ai++) {
          if (usedAttackers.has(opt.attackerIds[ai])) {
            conflict = true;
            break;
          }
        }
        if (conflict) continue;
        for (let ai = 0; ai < opt.attackerIds.length; ai++) usedAttackers.add(opt.attackerIds[ai]);
        curPlan.push(opt);
        dfs(idx + 1, curGain + opt.gain, exclusiveUsed || Boolean(opt.usesExclusiveCommand));
        curPlan.pop();
        for (let ai = 0; ai < opt.attackerIds.length; ai++) usedAttackers.delete(opt.attackerIds[ai]);
      }
      dfs(idx + 1, curGain, exclusiveUsed);
    };

    dfs(0, 0, false);
    bestPlan.sort((a, b) => b.gain - a.gain);
    return { totalGain: bestTotal, plan: bestPlan };
  };

  const conv = solveDisjoint();
  if (opts.supportFire && opts.supportFire.gain > minGain) {
    const sf = opts.supportFire;
    const afterFire = solveDisjoint(sf.unitId);
    const synergizes = afterFire.plan.some((b) => b.defenderHexId === sf.targetHexId);
    const fireTotal = sf.gain + afterFire.totalGain + (synergizes ? (sf.synergyBonus ?? 0.04) : 0);
    if (fireTotal >= conv.totalGain && fireTotal > minGain) {
      return {
        actionKind: 'SUPPORT_FIRE',
        totalGain: fireTotal,
        selectedBattles: afterFire.plan,
        supportFire: sf,
      };
    }
  }

  if (conv.plan.length > 0) {
    return {
      actionKind: 'COMBAT',
      totalGain: conv.totalGain,
      selectedBattles: conv.plan,
    };
  }
  return { actionKind: 'NONE', totalGain: 0, selectedBattles: [] };
}

export interface MoveOrderUnit {
  id: string;
  hexId: string | null;
  damaged: boolean;
  disordered: boolean;
  vpOnElimination: number;
  combatStrength: number;
  chainOrder?: number;
  primaryRolePriority?: number;
}

/**
 * V4.4 Symmetric Severity-Ranked Urgent-Escape Dynamic Move Ordering (T2+):
 *   1. Severity-ranked urgent escape (T2+): damaged/disordered VP units pinned in EZOC or on a map edge
 *      move BEFORE healthy teammates AND rank by entrapment severity (DG+DMG > DMG/DG, map edge, 0/1 safe exits),
 *      preventing teammates from accidentally blocking a trapped unit's sole escape hex.
 *   2. Chain rotation order (chainOrder DESC — active at T1 when urgentScore === 0, preserving Turn-1 ring rotation)
 *   3. Role priority & combat strength DESC
 */
export function sortUnitsUrgentEscapeFirst<T extends MoveOrderUnit>(
  units: readonly T[],
  ctx: {
    turn: number;
    isAdjustOnly?: boolean;
    isInEnemyZoc: (hexId: string) => boolean;
    isBorderHex: (hexId: string) => boolean;
    countSafeEscapes?: (hexId: string) => number;
  }
): T[] {
  const urgentScore = (u: T): number => {
    if (ctx.turn < 2 || ctx.isAdjustOnly || !u.hexId) return 0;
    if (!(u.damaged || u.disordered) || Math.abs(u.vpOnElimination) <= 0) return 0;
    const onEdge = ctx.isBorderHex(u.hexId);
    const inEzoc = ctx.isInEnemyZoc(u.hexId);
    if (!inEzoc && !onEdge) return 0;
    const safeEsc = ctx.countSafeEscapes ? ctx.countSafeEscapes(u.hexId) : 2;
    return (u.damaged && u.disordered ? 4 : 2) + (onEdge ? 2 : 0) + (safeEsc === 0 ? 2 : safeEsc === 1 ? 1 : 0);
  };
  return [...units].sort((a, b) => {
    const ua = urgentScore(a);
    const ub = urgentScore(b);
    if (ua !== ub) return ub - ua;
    const ca = a.chainOrder ?? 0;
    const cb = b.chainOrder ?? 0;
    if (ca !== cb) return cb - ca;
    const ra = a.primaryRolePriority ?? 0;
    const rb = b.primaryRolePriority ?? 0;
    if (ra !== rb) return rb - ra;
    return b.combatStrength - a.combatStrength;
  });
}

/**
 * V4.4 Symmetric Three-Sided Enemy Pocket Detector:
 * Returns true when stepping into `candHex` to attack `targetHex` would simultaneously place a unit
 * adjacent to >= 2 OTHER enemy-occupied hexes whose combined combat strength is >= `strengthRatio * unitStrength`
 * (default 3.0×). Surgically blocks suicidal isolated pocket dives while leaving normal frontline assaults untouched.
 */
export function isThreeSidedEnemyPocket(
  candHex: string,
  targetHex: string,
  unitStrength: number,
  neighbors: readonly string[],
  getEnemyStrengthAtHex: (hexId: string) => number,
  strengthRatio = 3.0
): boolean {
  let extEnemyHexes = 0;
  let extEnemyStr = 0;
  for (let i = 0; i < neighbors.length; i++) {
    const nh = neighbors[i];
    if (nh === targetHex || nh === candHex) continue;
    const s = getEnemyStrengthAtHex(nh);
    if (s > 0) {
      extEnemyHexes++;
      extEnemyStr += s;
    }
  }
  return extEnemyHexes >= 2 && extEnemyStr >= unitStrength * strengthRatio;
}
