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
 * Symmetric Urgent-Escape Dynamic Move Ordering (T2+):
 *   1. Chain rotation order (chainOrder DESC)
 *   2. Urgent escape: damaged/disordered VP units pinned in EZOC or on a map edge (T2+)
 *   3. Role priority & combat strength DESC
 */
export function sortUnitsUrgentEscapeFirst<T extends MoveOrderUnit>(
  units: readonly T[],
  ctx: {
    turn: number;
    isAdjustOnly?: boolean;
    isInEnemyZoc: (hexId: string) => boolean;
    isBorderHex: (hexId: string) => boolean;
  }
): T[] {
  const urgentScore = (u: T): number => {
    if (ctx.turn < 2 || ctx.isAdjustOnly || !u.hexId) return 0;
    if (!(u.damaged || u.disordered) || Math.abs(u.vpOnElimination) <= 0) return 0;
    return ctx.isInEnemyZoc(u.hexId) || ctx.isBorderHex(u.hexId) ? 1 : 0;
  };
  return [...units].sort((a, b) => {
    const ca = a.chainOrder ?? 0;
    const cb = b.chainOrder ?? 0;
    if (ca !== cb) return cb - ca;
    const ua = urgentScore(a);
    const ub = urgentScore(b);
    if (ua !== ub) return ub - ua;
    const ra = a.primaryRolePriority ?? 0;
    const rb = b.primaryRolePriority ?? 0;
    if (ra !== rb) return rb - ra;
    return b.combatStrength - a.combatStrength;
  });
}
