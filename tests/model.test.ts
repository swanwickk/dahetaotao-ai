import { describe, expect, it } from 'vitest';
import type { AbstractUnit, Faction, ScenarioMeta, WargameEnv } from '../src/env/wargameEnv';
import {
  backpropPolicySample,
  backpropValueSample,
  createRandomInitParams,
  policyHeadForward,
  valueNetForward,
  VN_INPUT_SIZE,
  VN_OFF_BLUE_PW1,
  VN_OFF_RED_PW1,
  VN_OFF_REL,
  VN_OFF_UATTN,
  VN_OFF_UW1,
  VN_OFF_W1,
  VN_OFF_W2,
  VN_OFF_W3,
  VN_OFF_WO,
  VN_OFF_WQ,
  VN_POLICY_IN,
  VN_TOTAL_PARAMS,
  VN_UNIT_IN,
} from '../src/model/graphValuePolicyNet';
import { encodeWeightsInt16Base64, decodeWeightsInt16Base64 } from '../src/model/weightCodec';
import { fillMovePolicyFeatures, fillUnitGraphFeatures } from '../src/model/featureExtractor';
import { planRingChainRotation, type RingUnit } from '../src/search/chainEncirclement';
import {
  isThreeSidedEnemyPocket,
  solveCombinatorialCombatPlan,
  sortUnitsUrgentEscapeFirst,
} from '../src/search/combinatorialCombat';
import { buildFastBoardIndex, computeFastReachableHexes, createNeighborCache } from '../src/pathfinding/fastHexIndex';
import { searchBestMove3Ply } from '../src/search/realRuleLookahead';
import { createAdamState, hybridDualHeadUpdate, type GameTrace } from '../training/selfPlayTrainer';
import { evaluateBilateralArenaGate, generateRotatingArenaSeeds } from '../training/bilateralArena';
import {
  PRETRAINED_BLUE_VALUE_NET_PARAMS,
  PRETRAINED_MODEL_META,
  PRETRAINED_VALUE_NET_PARAMS,
} from '../weights/pretrained_97k_int16';
import {
  combineDualHeadScore,
  computeHexX4V9,
  createV9Scratch,
  policyHeadForwardV9,
  V9_HEX_IN,
  valueNetForwardV9,
  VN_V9_TOTAL_PARAMS,
  type AbstractHexTopology,
} from '../src/model/hexConvTransformerV9';
import { planJointPhaseSymmetric, selectNextJointPlanMove } from '../src/search/jointPhasePlanner';
import {
  PRETRAINED_V9_BLUE_PARAMS,
  PRETRAINED_V9_MODEL_META,
  PRETRAINED_V9_RED_PARAMS,
} from '../weights/pretrained_173k_v9_dual_int16';

function makeSyntheticGridEnv() {
  const meta: ScenarioMeta = {
    mapCols: 10,
    mapRows: 10,
    maxTurn: 7,
    keyCityHexIds: ['0404'],
    primaryObjectiveHexId: '0404',
    totalRedUnits: 4,
    totalBlueUnits: 4,
  };
  const parse = (id: string) => ({ col: parseInt(id.slice(0, 2), 10), row: parseInt(id.slice(2, 4), 10) });
  const fmt = (c: number, r: number) => `${String(c).padStart(2, '0')}${String(r).padStart(2, '0')}`;
  const getNeighbors = createNeighborCache((id: string) => {
    const { col, row } = parse(id);
    const dirs = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
      [1, 1],
      [-1, -1],
    ];
    const res: string[] = [];
    for (const [dc, dr] of dirs) {
      const nc = col + dc;
      const nr = row + dr;
      if (nc >= 1 && nc <= 10 && nr >= 1 && nr <= 10) res.push(fmt(nc, nr));
    }
    return res;
  });
  const dist = (a: string, b: string) => {
    const pa = parse(a);
    const pb = parse(b);
    return Math.max(Math.abs(pa.col - pb.col), Math.abs(pa.row - pb.row));
  };

  interface MockState {
    turn: number;
    units: Record<string, AbstractUnit>;
    redCities: string[];
  }

  const env: WargameEnv<MockState> = {
    getScenarioMeta: () => meta,
    parseHexCoord: parse,
    hexDistance: dist,
    getNeighbors,
    isUrbanHex: (h) => h === '0404',
    isCityHex: (h) => h === '0404',
    getTurn: (s) => s.turn,
    getPhaseName: () => 'RED_MOVE_1',
    isImmediateAdjustPhase: () => false,
    getUnits: (s) => Object.values(s.units),
    getUnitById: (s, id) => s.units[id],
    getUnitsAtHex: (s, h, f) =>
      Object.values(s.units).filter((u) => !u.eliminated && u.hexId === h && (!f || u.faction === f)),
    getRedControlledCities: (s) => s.redCities,
    computeLiveScore: (s) => s.redCities.length,
    isInEnemyZoc: (s, h, f) => {
      if (h === '0404') return false;
      const enemy: Faction = f === 'RED' ? 'BLUE' : 'RED';
      return getNeighbors(h).some((nb) =>
        Object.values(s.units).some((u) => !u.eliminated && u.hexId === nb && u.faction === enemy)
      );
    },
    getReachableHexes: (s, uid, ov) => {
      const u = s.units[uid];
      const idx = buildFastBoardIndex(Object.values(s.units), uid, u.faction, {
        getNeighbors,
        isUrbanHex: (h) => h === '0404',
        blocksZocEdge: () => false,
      });
      const mp = ov?.overrideMp ?? u.remainingMp;
      const raw = computeFastReachableHexes(u.hexId!, mp, u.countsTowardStacking, 2, idx, {
        getNeighbors,
        isUrbanHex: (h) => h === '0404',
        blocksZocEdge: () => false,
        stepTerrainCost: () => 1,
        isRiverNoBridge: () => false,
      });
      const out = new Map<string, { hexId: string; cost: number }>();
      for (const [k, v] of raw.entries()) out.set(k, { hexId: v.hexId, cost: v.cost });
      return out;
    },
    cloneForSim: (s) => ({
      turn: s.turn,
      redCities: [...s.redCities],
      units: Object.fromEntries(Object.entries(s.units).map(([k, v]) => [k, { ...v }])),
    }),
    simMoveUnit: (s, uid, toHex) => {
      s.units[uid].hexId = toHex;
    },
  };

  return { env, getNeighbors };
}

describe('dahetaotao-ai Core Model, Search & Training Verification', () => {
  it('decodes pretrained 97,419 Int16 weights cleanly and maintains < 5e-5 quantization error', () => {
    expect(PRETRAINED_VALUE_NET_PARAMS.length).toBe(VN_TOTAL_PARAMS);
    expect(VN_TOTAL_PARAMS).toBe(97419);
    expect(PRETRAINED_MODEL_META.paramCount).toBe(97419);
    for (let i = 0; i < PRETRAINED_VALUE_NET_PARAMS.length; i++) {
      expect(Number.isFinite(PRETRAINED_VALUE_NET_PARAMS[i])).toBe(true);
    }

    const encoded = encodeWeightsInt16Base64(PRETRAINED_VALUE_NET_PARAMS);
    expect(encoded.count).toBe(VN_TOTAL_PARAMS);
    expect(encoded.maxAbsError).toBeLessThan(5e-5);
    const decoded = decodeWeightsInt16Base64(encoded.base64, encoded.scale, encoded.count);
    expect(decoded.length).toBe(VN_TOTAL_PARAMS);
    for (let i = 0; i < 200; i += 17) {
      expect(Math.abs(decoded[i] - PRETRAINED_VALUE_NET_PARAMS[i])).toBeLessThan(5e-5);
    }
  });

  it('produces finite forward outputs and exact analytical gradients matching finite differences', () => {
    const params = createRandomInitParams(42);
    const feat = new Float64Array(VN_INPUT_SIZE);
    for (let i = 0; i < VN_INPUT_SIZE; i++) feat[i] = Math.sin(i * 0.37) * 0.5;
    const nU = 4;
    const unitFlat = new Float64Array(nU * VN_UNIT_IN);
    for (let u = 0; u < nU; u++) {
      unitFlat[u * VN_UNIT_IN + 0] = u < 2 ? 1 : -1;
      for (let k = 1; k < VN_UNIT_IN; k++) {
        unitFlat[u * VN_UNIT_IN + k] = Math.cos((u + 1) * k * 0.29) * 0.4;
      }
    }

    const target = 0.75;
    const pred0 = valueNetForward(params, feat, unitFlat, nU);
    expect(Number.isFinite(pred0)).toBe(true);

    const grad = new Float64Array(VN_TOTAL_PARAMS);
    backpropValueSample(params, grad, feat, unitFlat, nU, target, 1.0, false);

    // Check numerical gradients across EVERY layer of the Value + Graph Self-Attention network
    const probeIndices = [
      3,
      VN_OFF_UW1 + 5,
      VN_OFF_WQ + 11,
      VN_OFF_WO + 7,
      VN_OFF_REL + 2,
      VN_OFF_UATTN + 13,
      VN_OFF_W1 + 42,
      VN_OFF_W2 + 19,
      VN_OFF_W3 + 4,
    ];
    const eps = 1e-6;
    for (const idx of probeIndices) {
      const orig = params[idx];
      params[idx] = orig + eps;
      const lp = 0.5 * Math.pow(valueNetForward(params, feat, unitFlat, nU) - target, 2);
      params[idx] = orig - eps;
      const lm = 0.5 * Math.pow(valueNetForward(params, feat, unitFlat, nU) - target, 2);
      params[idx] = orig;
      const numGrad = (lp - lm) / (2 * eps);
      expect(Math.abs(grad[idx] - numGrad)).toBeLessThan(1e-5);
    }

    // Check Policy Head analytical gradients (both RED & BLUE)
    const numCands = 4;
    const candFlat = new Float64Array(numCands * VN_POLICY_IN);
    for (let i = 0; i < candFlat.length; i++) candFlat[i] = Math.sin(i * 0.21) * 0.5;
    for (const faction of ['RED', 'BLUE'] as const) {
      const pGrad = new Float64Array(VN_TOTAL_PARAMS);
      const chosen = 2;
      backpropPolicySample(params, pGrad, candFlat, numCands, chosen, faction, 1.0, 0.0);
      const baseOff = faction === 'RED' ? VN_OFF_RED_PW1 : VN_OFF_BLUE_PW1;
      for (const idx of [baseOff + 3, baseOff + 50, baseOff + VN_POLICY_IN * 96 + 5]) {
        const orig = params[idx];
        const evalLoss = () => {
          const logits = Array.from({ length: numCands }, (_, c) =>
            policyHeadForward(params, candFlat.subarray(c * VN_POLICY_IN, (c + 1) * VN_POLICY_IN), faction)
          );
          const m = Math.max(...logits);
          const exps = logits.map((x) => Math.exp(x - m));
          const sum = exps.reduce((a, b) => a + b, 0);
          return -Math.log(exps[chosen] / sum);
        };
        params[idx] = orig + eps;
        const lp = evalLoss();
        params[idx] = orig - eps;
        const lm = evalLoss();
        params[idx] = orig;
        const numGrad = (lp - lm) / (2 * eps);
        expect(Math.abs(pGrad[idx] - numGrad)).toBeLessThan(1e-5);
      }
    }
  });

  it('closes a 6-hex encirclement ring via BFS multi-hop chain rotation while respecting solo-guard safety at source', () => {
    const ring = ['R0', 'R1', 'R2', 'R3', 'R4', 'R5'];
    // R0 is empty; R1 has a support unit + mover; R2 has 2 strong units (source stack)
    const units: RingUnit[] = [
      { id: 'sup1', hexId: 'R1', combatStrength: 1, isSupportUnit: true, canMove: false },
      { id: 'u1', hexId: 'R1', combatStrength: 5, canMove: true },
      { id: 'u2', hexId: 'R2', combatStrength: 5, canMove: true },
      { id: 'u3', hexId: 'R2', combatStrength: 4, canMove: true },
      { id: 'u4', hexId: 'R3', combatStrength: 4, canMove: false },
      { id: 'u5', hexId: 'R4', combatStrength: 4, canMove: false },
      { id: 'u6', hexId: 'R5', combatStrength: 4, canMove: false },
    ];
    const reach = new Map<string, Set<string>>([
      ['u1', new Set(['R0', 'R2'])],
      ['u2', new Set(['R1', 'R3'])],
      ['u3', new Set(['R1', 'R3'])],
    ]);
    // sup1 cannot be left solo at R1; chain must continue to R2 so u2 replaces u1 at R1!
    const steps = planRingChainRotation(ring, units, new Set(), reach, (_hx, rem) => !rem.isSupportUnit);
    expect(steps).toEqual([
      { unitId: 'u1', fromHex: 'R1', toHex: 'R0' },
      { unitId: 'u2', fromHex: 'R2', toHex: 'R1' },
    ]);
  });

  it('extracts unit/policy features and uses Real-Rule 3-Ply lookahead to avoid edge traps', () => {
    const { env } = makeSyntheticGridEnv();
    const state = {
      turn: 4,
      redCities: [],
      units: {
        r1: {
          id: 'r1',
          faction: 'RED' as const,
          hexId: '0204',
          eliminated: false,
          onReinforceTrack: false,
          damaged: true,
          disordered: false,
          movedThisPhase: false,
          remainingMp: 4,
          baseMove: 4,
          combatStrength: 3,
          vpOnElimination: -2,
          countsTowardStacking: true,
        },
        b1: {
          id: 'b1',
          faction: 'BLUE' as const,
          hexId: '0404',
          eliminated: false,
          onReinforceTrack: false,
          damaged: false,
          disordered: false,
          movedThisPhase: false,
          remainingMp: 4,
          baseMove: 4,
          combatStrength: 6,
          vpOnElimination: 1,
          countsTowardStacking: true,
        },
        b2: {
          id: 'b2',
          faction: 'BLUE' as const,
          hexId: '0405',
          eliminated: false,
          onReinforceTrack: false,
          damaged: false,
          disordered: false,
          movedThisPhase: false,
          remainingMp: 4,
          baseMove: 4,
          combatStrength: 5,
          vpOnElimination: 1,
          countsTowardStacking: true,
        },
      },
    };

    const uBuf = new Float64Array(36 * VN_UNIT_IN);
    const nU = fillUnitGraphFeatures(uBuf, env, state);
    expect(nU).toBe(3);

    const pBuf = new Float64Array(VN_POLICY_IN);
    fillMovePolicyFeatures(pBuf, env, state, state.units.r1, '0104', -1);
    expect(pBuf[13]).toBe(1); // damaged flag

    const reach = [...env.getReachableHexes(state, 'r1').keys()];
    expect(reach.length).toBeGreaterThan(3);

    // Compare border corner hex '0101' vs open interior hex '0407' under flat Ply-1 scores
    const res = searchBestMove3Ply(
      env,
      state,
      state.units.r1,
      ['0104', '0507'],
      () => 0,
      () => 0
    );
    const wallCand = res.candidates.find((c) => c.hexId === '0104')!;
    const openCand = res.candidates.find((c) => c.hexId === '0507')!;
    expect(wallCand.ply3TrapPenalty).toBeGreaterThan(openCand.ply3TrapPenalty);
    expect(res.bestHex).toBe('0507');

    // V4.2 Exact Final-Turn Horizon: when noEnemyTurnLeft=true, skip phantom next-turn Ply-2/Ply-3 penalties
    const resTerminal = searchBestMove3Ply(
      env,
      { ...state, turn: 7 },
      state.units.r1,
      ['0104', '0507'],
      () => 0,
      () => 0,
      { noEnemyTurnLeft: true }
    );
    const termWall = resTerminal.candidates.find((c) => c.hexId === '0104')!;
    expect(termWall.ply3TrapPenalty).toBe(0);
    expect(termWall.simEnemiesMoved).toBe(0);

    // Dual-Brain pretrained weights verification (RED g13 vs BLUE g12 distinct tensors)
    expect(PRETRAINED_MODEL_META.dualBrain).toBe(true);
    expect(PRETRAINED_BLUE_VALUE_NET_PARAMS.length).toBe(VN_TOTAL_PARAMS);
    let diffCnt = 0;
    for (let i = 0; i < VN_TOTAL_PARAMS; i++) {
      if (Math.abs(PRETRAINED_VALUE_NET_PARAMS[i] - PRETRAINED_BLUE_VALUE_NET_PARAMS[i]) > 1e-6) diffCnt++;
    }
    expect(diffCnt).toBeGreaterThan(1000);
  });

  it('enforces unbiased Value Head isolation, opening-only expert BC, and bilateral Arena gating', () => {
    const params = createRandomInitParams(7);
    const adam = createAdamState();
    const makeTrace = (finalScore: number, turn: number, isStay: boolean): GameTrace => {
      const cand = new Array<number>(2 * VN_POLICY_IN).fill(0);
      cand[24] = 0.1;
      cand[25] = 0.2;
      cand[26] = isStay ? 0.1 : 0.4;
      cand[27] = isStay ? 0.2 : 0.5;
      return {
        featuresFlat: new Array<number>(VN_INPUT_SIZE).fill(0.1),
        unitFeatsPerState: [new Array<number>(VN_UNIT_IN).fill(0.1)],
        numUnitsPerState: [1],
        turns: [turn],
        numStates: 1,
        finalScore,
        policySamples: [{ candFeatsFlat: cand, numCands: 2, chosenIdx: 0, faction: 'RED', turn }],
      };
    };

    const expertT3 = makeTrace(2, 3, false);
    const stayTrace = makeTrace(3, 1, true);
    const selfPlayWin = makeTrace(2, 4, false);
    selfPlayWin.searchSamples = [
      { feat: new Array<number>(VN_INPUT_SIZE).fill(0.1), unitFlat: new Array<number>(VN_UNIT_IN).fill(0.1), numUnits: 1, searchValRed: -1.5, faction: 'RED' },
      { feat: new Array<number>(VN_INPUT_SIZE).fill(0.2), unitFlat: new Array<number>(VN_UNIT_IN).fill(0.1), numUnits: 1, searchValRed: -0.5, faction: 'RED' },
    ];
    const shiftedWin = makeTrace(2, 4, false);
    shiftedWin.searchSamples = [
      { feat: new Array<number>(VN_INPUT_SIZE).fill(0.1), unitFlat: new Array<number>(VN_UNIT_IN).fill(0.1), numUnits: 1, searchValRed: 8.5, faction: 'RED' },
      { feat: new Array<number>(VN_INPUT_SIZE).fill(0.2), unitFlat: new Array<number>(VN_UNIT_IN).fill(0.1), numUnits: 1, searchValRed: 9.5, faction: 'RED' },
    ];
    const pCopy1 = new Float64Array(params);
    const pCopy2 = new Float64Array(params);
    const m1 = hybridDualHeadUpdate(pCopy1, createAdamState(), [expertT3, stayTrace, selfPlayWin], 0.001, 0.0004, {
      expertTraces: new Set([expertT3]),
      maxExpertBcTurn: 2,
      distillWeight: 0.25,
      redOnly: true,
    });
    const m2 = hybridDualHeadUpdate(pCopy2, createAdamState(), [expertT3, stayTrace, shiftedWin], 0.001, 0.0004, {
      expertTraces: new Set([expertT3]),
      maxExpertBcTurn: 2,
      distillWeight: 0.25,
      redOnly: true,
    });
    // Expert trace excluded from Value Head (only 2 self-play traces counted), expert T3 skipped for BC, stay skipped!
    expect(m1.valSamples).toBe(2);
    expect(m1.distillSamples).toBe(2);
    expect(m1.redPolSamples).toBe(1);
    // Zero-mean alignment invariant: adding +10.0 constant shift to all search targets produces IDENTICAL distillMse & parameter update!
    expect(m1.distillMse).toBeCloseTo(m2.distillMse, 10);
    expect(pCopy1[150]).toBeCloseTo(pCopy2[150], 10);

    // Bilateral Arena gatekeeper
    const seeds1 = generateRotatingArenaSeeds(1, 24);
    const seeds2 = generateRotatingArenaSeeds(2, 24);
    expect(seeds1.length).toBe(24);
    expect(seeds1[0]).not.toBe(seeds2[0]);

    const promote = evaluateBilateralArenaGate(
      1900,
      { games: 24, sumScore: 12, redMoved: 90, redMovable: 100, redCasualties: 36, blueCasualties: 60 },
      { games: 24, sumScore: -12, redMoved: 90, redMovable: 100, redCasualties: 48, blueCasualties: 48 },
      { games: 24, sumScore: 0, redMoved: 90, redMovable: 100, redCasualties: 40, blueCasualties: 40 },
      { games: 24, sumScore: 0, redMoved: 90, redMovable: 100, redCasualties: 40, blueCasualties: 40 }
    );
    expect(promote.promoted).toBe(true);
    expect(promote.bilateralMargin).toBeCloseTo(0.5);
    expect(promote.newElo).toBeGreaterThan(1900);

    const rollback = evaluateBilateralArenaGate(
      1900,
      { games: 24, sumScore: -24, redMoved: 90, redMovable: 100, redCasualties: 50, blueCasualties: 40 },
      { games: 24, sumScore: 12, redMoved: 90, redMovable: 100, redCasualties: 40, blueCasualties: 50 },
      { games: 24, sumScore: 0, redMoved: 90, redMovable: 100, redCasualties: 40, blueCasualties: 40 },
      { games: 24, sumScore: 0, redMoved: 90, redMovable: 100, redCasualties: 40, blueCasualties: 40 }
    );
    expect(rollback.promoted).toBe(false);
    expect(rollback.shouldRollback).toBe(true);
  });

  it('allocates shared attackers via combinatorial Branch-and-Bound and orders urgent-escape units first (V4.3)', () => {
    // Target A can be hit at 4:1 (+0.55) using shared u1 + u2 + u3, OR at 3:1 (+0.42) using exclusive u2 + u3.
    // Target B can be hit at 4:1 (+0.52) using shared u1 + u4.
    // Greedy picks u1+u2+u3 -> A (+0.55); Combinatorial picks (u2+u3 -> A) + (u1+u4 -> B) = +0.94!
    const plan = solveCombinatorialCombatPlan([
      {
        defenderHexId: 'T_A',
        options: [
          { draft: 'A_full', defenderHexId: 'T_A', attackerIds: ['u1', 'u2', 'u3'], gain: 0.55 },
          { draft: 'A_excl', defenderHexId: 'T_A', attackerIds: ['u2', 'u3'], gain: 0.42 },
        ],
      },
      {
        defenderHexId: 'T_B',
        options: [{ draft: 'B_combo', defenderHexId: 'T_B', attackerIds: ['u1', 'u4'], gain: 0.52 }],
      },
    ]);
    expect(plan.actionKind).toBe('COMBAT');
    expect(plan.totalGain).toBeCloseTo(0.94, 5);
    expect(plan.selectedBattles.map((b) => b.draft)).toEqual(['B_combo', 'A_excl']);

    // Fire-support synergy: firing sfUnit on T_A before u2+u3 assault yields higher phase EV
    const firePlan = solveCombinatorialCombatPlan(
      [
        {
          defenderHexId: 'T_A',
          options: [
            { draft: 'A_with_sf', defenderHexId: 'T_A', attackerIds: ['sfUnit', 'u2'], gain: 0.50 },
            { draft: 'A_no_sf', defenderHexId: 'T_A', attackerIds: ['u2'], gain: 0.36 },
          ],
        },
      ],
      { supportFire: { unitId: 'sfUnit', targetHexId: 'T_A', gain: 0.20, synergyBonus: 0.04 } }
    );
    expect(firePlan.actionKind).toBe('SUPPORT_FIRE');
    expect(firePlan.totalGain).toBeCloseTo(0.60, 5);

    // Urgent-escape move ordering on Turn 4 (V4.4 severity-ranked): trapped edge unit with 0 safe exits moves BEFORE open-EZOC wounded unit AND BEFORE healthy unit
    const ordered = sortUnitsUrgentEscapeFirst(
      [
        { id: 'healthy_strong', hexId: '0505', damaged: false, disordered: false, vpOnElimination: -2, combatStrength: 6 },
        { id: 'wounded_open_ezoc', hexId: '0404', damaged: true, disordered: false, vpOnElimination: -2, combatStrength: 2 },
        { id: 'wounded_edge_trapped', hexId: '0105', damaged: true, disordered: false, vpOnElimination: -2, combatStrength: 2 },
      ],
      {
        turn: 4,
        isInEnemyZoc: (h) => h === '0404' || h === '0105',
        isBorderHex: (h) => h === '0105',
        countSafeEscapes: (h) => (h === '0105' ? 0 : 2),
      }
    );
    expect(ordered.map((u) => u.id)).toEqual(['wounded_edge_trapped', 'wounded_open_ezoc', 'healthy_strong']);

    // V4.4 3-sided enemy pocket guard: blocks weak unit diving between >=2 other heavy enemy hexes (>=3x str), allows strong breakthrough unit
    const pocketNbs = ['E_TGT', 'E_SIDE1', 'E_SIDE2', 'OPEN1', 'OPEN2', 'OPEN3'];
    const enemyStr = (h: string) => (h === 'E_TGT' ? 10 : h === 'E_SIDE1' ? 10 : h === 'E_SIDE2' ? 5 : 0);
    expect(isThreeSidedEnemyPocket('POCKET', 'E_TGT', 3, pocketNbs, enemyStr)).toBe(true);
    expect(isThreeSidedEnemyPocket('POCKET', 'E_TGT', 6, pocketNbs, enemyStr)).toBe(false);

    // V4.5 real-pathfinder road-dash Ply-2 extension & vulnerable adjust-phase Ply-3 check
    expect(PRETRAINED_MODEL_META.architectureTag).toContain('v4.5');
    const { env } = makeSyntheticGridEnv();
    const adjustEnv = { ...env, isImmediateAdjustPhase: () => true };
    const redUnit: AbstractUnit = {
      id: 'red_wounded',
      faction: 'RED',
      hexId: '0202',
      combatStrength: 2,
      baseMove: 5,
      remainingMp: 4,
      damaged: true,
      disordered: true,
      eliminated: false,
      onReinforceTrack: false,
      movedThisPhase: false,
      countsTowardStacking: true,
      vpOnElimination: -2,
    };
    const bluePinner: AbstractUnit = {
      id: 'blue_pinner',
      faction: 'BLUE',
      hexId: '0302',
      combatStrength: 6,
      baseMove: 4,
      remainingMp: 4,
      damaged: false,
      disordered: false,
      eliminated: false,
      onReinforceTrack: false,
      movedThisPhase: false,
      countsTowardStacking: true,
      vpOnElimination: 1,
    };
    const stV45 = { turn: 3, redCities: ['0404'], units: { red_wounded: redUnit, blue_pinner: bluePinner } };
    const resV45 = searchBestMove3Ply(
      adjustEnv,
      stV45,
      redUnit,
      ['0101', '0505'],
      () => 0,
      () => 0,
      { canUseRoadDash: () => true }
    );
    const cornerCand = resV45.candidates.find((c) => c.hexId === '0101');
    const openCand = resV45.candidates.find((c) => c.hexId === '0505');
    expect(cornerCand!.ply3TrapPenalty).toBeGreaterThan(openCand!.ply3TrapPenalty);
    expect(resV45.bestHex).toBe('0505');
  });

  it('decodes v9.0 Dual-Brain 173,358x2 weights and runs HexConv + Entity Transformer + Dual-Head Hazard forward pass', () => {
    expect(PRETRAINED_V9_MODEL_META.dualBrain).toBe(true);
    expect(PRETRAINED_V9_MODEL_META.paramCount).toBe(VN_V9_TOTAL_PARAMS);
    expect(PRETRAINED_V9_RED_PARAMS.length).toBe(VN_V9_TOTAL_PARAMS);
    expect(PRETRAINED_V9_BLUE_PARAMS.length).toBe(VN_V9_TOTAL_PARAMS);

    let diffCount = 0;
    for (let i = 0; i < VN_V9_TOTAL_PARAMS; i++) {
      if (Math.abs(PRETRAINED_V9_RED_PARAMS[i] - PRETRAINED_V9_BLUE_PARAMS[i]) > 1e-6) diffCount++;
    }
    expect(diffCount).toBeGreaterThan(10000);

    // Build a synthetic 16-hex 4x4 abstract topology (zero copyrighted map data)
    const numHexes = 16;
    const neighbors: number[][] = [];
    const idToIndex: Record<string, number> = {};
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const idx = r * 4 + c;
        idToIndex[`0${c + 1}0${r + 1}`] = idx;
        const nb: number[] = [];
        if (c > 0) nb.push(idx - 1);
        if (c < 3) nb.push(idx + 1);
        if (r > 0) nb.push(idx - 4);
        if (r < 3) nb.push(idx + 4);
        neighbors.push(nb);
      }
    }
    const topo: AbstractHexTopology = { numHexes, neighbors, idToIndex };
    const sc = createV9Scratch(numHexes);
    const feat = new Float64Array(VN_INPUT_SIZE).fill(0.15);
    const unitFlat = new Float64Array(2 * VN_UNIT_IN);
    unitFlat[0] = 1;
    unitFlat[1] = 0.5;
    unitFlat[VN_UNIT_IN] = -1;
    unitFlat[VN_UNIT_IN + 1] = 0.6;
    const hexFeat = new Float32Array(numHexes * V9_HEX_IN);
    hexFeat[0 * V9_HEX_IN] = 1;
    hexFeat[0 * V9_HEX_IN + 9] = 0.5;
    hexFeat[5 * V9_HEX_IN] = 1;
    hexFeat[5 * V9_HEX_IN + 13] = 0.6;

    const [vRed, hRed] = valueNetForwardV9(PRETRAINED_V9_RED_PARAMS, feat, unitFlat, 2, hexFeat, topo, sc);
    const [vBlue, hBlue] = valueNetForwardV9(PRETRAINED_V9_BLUE_PARAMS, feat, unitFlat, 2, hexFeat, topo, sc);
    expect(Number.isFinite(vRed)).toBe(true);
    expect(Number.isFinite(vBlue)).toBe(true);
    expect(hRed).not.toBeNull();
    expect(hBlue).not.toBeNull();
    expect(hRed!).toBeGreaterThanOrEqual(0);
    expect(hBlue!).toBeGreaterThanOrEqual(0);

    // Dual-head threshold penalty applies on Turn 2+ when hazard > thresh, and is disabled during setup
    const scoreSetup = combineDualHeadScore(1.0, 2.0, 'RED', 0.48, 0.52, 1, true);
    const scoreT1 = combineDualHeadScore(1.0, 2.0, 'RED', 0.48, 0.52, 1, false);
    const scoreT3 = combineDualHeadScore(1.0, 2.0, 'RED', 0.48, 0.52, 3, false);
    expect(scoreSetup).toBeCloseTo(1.0, 6);
    expect(scoreT1).toBeLessThan(scoreSetup);
    expect(scoreT3).toBeLessThan(scoreT1);

    // Spatial- & move-context-conditioned v9 policy forward pass
    computeHexX4V9(PRETRAINED_V9_RED_PARAMS, hexFeat, topo, sc);
    const polFeat = new Float64Array(VN_POLICY_IN).fill(0.2);
    const lg = policyHeadForwardV9(PRETRAINED_V9_RED_PARAMS, polFeat, sc.hexX4, 0, 1, 'RED', sc);
    expect(Number.isFinite(lg)).toBe(true);
  });

  it('plans joint multi-unit phase moves and prioritizes critically trapped evacuation & vacating order', () => {
    const { env } = makeSyntheticGridEnv();
    const uTrapped: AbstractUnit = {
      id: 'red_trapped',
      faction: 'RED',
      hexId: '0102',
      combatStrength: 3,
      baseMove: 5,
      remainingMp: 5,
      damaged: true,
      disordered: false,
      eliminated: false,
      onReinforceTrack: false,
      movedThisPhase: false,
      countsTowardStacking: true,
      vpOnElimination: -2,
    };
    const uSupport: AbstractUnit = {
      id: 'red_support',
      faction: 'RED',
      hexId: '0202',
      combatStrength: 5,
      baseMove: 5,
      remainingMp: 5,
      damaged: false,
      disordered: false,
      eliminated: false,
      onReinforceTrack: false,
      movedThisPhase: false,
      countsTowardStacking: true,
      vpOnElimination: -2,
    };
    const uBlue: AbstractUnit = {
      id: 'blue_guard',
      faction: 'BLUE',
      hexId: '0103',
      combatStrength: 5,
      baseMove: 4,
      remainingMp: 4,
      damaged: false,
      disordered: false,
      eliminated: false,
      onReinforceTrack: false,
      movedThisPhase: false,
      countsTowardStacking: true,
      vpOnElimination: 1,
    };
    const st = {
      turn: 4,
      redCities: ['0404'],
      units: { red_trapped: uTrapped, red_support: uSupport, blue_guard: uBlue },
    };

    const plan = planJointPhaseSymmetric(env, st, 'RED', ['red_trapped', 'red_support'], {
      scoreLead: 1,
      evalUnitCandidate: (_s, u, h) => {
        const p = env.parseHexCoord(h);
        // Prefer interior hexes away from edge
        return p.col * 0.3 + p.row * 0.2 + (u.id === 'red_trapped' && h === '0402' ? 1.0 : 0);
      },
      evalPhaseEnd: (_orig, after) => {
        const ut = env.getUnitById(after, 'red_trapped')!;
        const us = env.getUnitById(after, 'red_support')!;
        const pt = env.parseHexCoord(ut.hexId!);
        const ps = env.parseHexCoord(us.hexId!);
        return {
          score: pt.col * 0.8 + ps.col * 0.4,
          unitRisk: new Map([['red_trapped', 1.2]]),
        };
      },
    });

    expect(plan.targets.size).toBeGreaterThan(0);
    const nextMove = selectNextJointPlanMove(env, st, 'RED', plan, (u) => (u.id === 'red_trapped' ? 6 : 0));
    expect(nextMove).not.toBeNull();
    expect(nextMove!.unitId).toBe('red_trapped');
  });
});
