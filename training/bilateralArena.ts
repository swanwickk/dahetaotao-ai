/**
 * Rotating-Seed Bilateral Arena Gatekeeper & Elo Rating Evaluator
 *
 * In asymmetric wargames, mirror self-play scores can rise artificially simply
 * because the defending faction weakens. This gatekeeper enforces swapped-sides
 * head-to-head evaluation (`Chall(RED) vs Ref(BLUE)` and `Ref(RED) vs Chall(BLUE)`)
 * over fresh rotating seeds, checking activity and casualty health before promotion.
 */

export interface ArenaSideStats {
  games: number;
  sumScore: number; // RED-perspective cumulative score
  redMoved: number;
  redMovable: number;
  redCasualties: number;
  blueCasualties: number;
}

export interface BilateralGateConfig {
  /** Minimum bilateral net margin (VP/game) required for promotion (default 0.40). */
  minBilateralMargin?: number;
  /** Minimum active movement rate to prevent passive collapse (default 0.45). */
  minMoveRate?: number;
  /** Rollback immediately if bilateral margin falls below this threshold (default -0.50). */
  rollbackMargin?: number;
  /** Max allowed RED casualty regression vs reference (default +0.35/game). */
  maxCasualtyRegression?: number;
}

export interface BilateralGateDecision {
  promoted: boolean;
  shouldRollback: boolean;
  bilateralMargin: number;
  challAsRedAvg: number;
  refAsRedAvg: number;
  challMoveRate: number;
  mirrorMoveRate: number;
  newElo: number;
  reason: string;
}

export function generateRotatingArenaSeeds(roundIdx: number, count = 24): number[] {
  const base = 100000 + roundIdx * 7919;
  const seeds: number[] = [];
  for (let i = 0; i < count; i++) {
    seeds.push(base + i * 1013 + 37);
  }
  return seeds;
}

export function evaluateBilateralArenaGate(
  refElo: number,
  challAsRed: ArenaSideStats,
  refAsRed: ArenaSideStats,
  challMirror: ArenaSideStats,
  refMirror: ArenaSideStats,
  cfg: BilateralGateConfig = {}
): BilateralGateDecision {
  const minMargin = cfg.minBilateralMargin ?? 0.40;
  const minMoveRate = cfg.minMoveRate ?? 0.45;
  const rollbackMargin = cfg.rollbackMargin ?? -0.50;
  const maxCasReg = cfg.maxCasualtyRegression ?? 0.35;

  const challAsRedAvg = challAsRed.sumScore / Math.max(1, challAsRed.games);
  const refAsRedAvg = refAsRed.sumScore / Math.max(1, refAsRed.games);
  const bilateralMargin = (challAsRedAvg - refAsRedAvg) / 2;

  const challMoveRate = challAsRed.redMovable > 0 ? challAsRed.redMoved / challAsRed.redMovable : 1;
  const mirrorMoveRate = challMirror.redMovable > 0 ? challMirror.redMoved / challMirror.redMovable : 1;

  const challCas = challAsRed.redCasualties / Math.max(1, challAsRed.games);
  const refCas = refMirror.redCasualties / Math.max(1, refMirror.games);

  const eloDelta = Math.round(Math.max(-90, Math.min(90, bilateralMargin * 45)));
  const newElo = refElo + eloDelta;

  const healthyMove = challMoveRate >= minMoveRate && mirrorMoveRate >= minMoveRate;
  const healthyCasualty = challCas <= refCas + maxCasReg;

  if (bilateralMargin >= minMargin && healthyMove && healthyCasualty) {
    return {
      promoted: true,
      shouldRollback: false,
      bilateralMargin,
      challAsRedAvg,
      refAsRedAvg,
      challMoveRate,
      mirrorMoveRate,
      newElo,
      reason: `Promoted: bilateral margin +${bilateralMargin.toFixed(2)} VP/g (>= ${minMargin}), healthy activity & casualties`,
    };
  }

  const shouldRollback = bilateralMargin <= rollbackMargin || !healthyMove;
  return {
    promoted: false,
    shouldRollback,
    bilateralMargin,
    challAsRedAvg,
    refAsRedAvg,
    challMoveRate,
    mirrorMoveRate,
    newElo,
    reason: shouldRollback
      ? `Rollback: margin ${bilateralMargin.toFixed(2)} VP/g or moveRate ${(challMoveRate * 100).toFixed(1)}% below guard`
      : `Continue: margin ${bilateralMargin.toFixed(2)} VP/g within exploration window`,
  };
}
