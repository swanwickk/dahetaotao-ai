import type { Faction } from '../env/wargameEnv';
import {
  VN_ATTN_HEADS,
  VN_H1_SIZE,
  VN_H2_SIZE,
  VN_HEAD_DIM,
  VN_INPUT_SIZE,
  VN_MAX_UNITS,
  VN_MLP_IN,
  VN_OFF_B1,
  VN_OFF_B2,
  VN_OFF_B3,
  VN_OFF_BLUE_PB1,
  VN_OFF_BLUE_PB2,
  VN_OFF_BLUE_PW1,
  VN_OFF_BLUE_PW2,
  VN_OFF_BO,
  VN_OFF_RED_PB1,
  VN_OFF_RED_PB2,
  VN_OFF_RED_PW1,
  VN_OFF_RED_PW2,
  VN_OFF_REL,
  VN_OFF_SKIP,
  VN_OFF_UATTN,
  VN_OFF_UB1,
  VN_OFF_UW1,
  VN_OFF_W1,
  VN_OFF_W2,
  VN_OFF_W3,
  VN_OFF_WK,
  VN_OFF_WO,
  VN_OFF_WQ,
  VN_OFF_WV,
  VN_POLICY_H,
  VN_POLICY_IN,
  VN_TOTAL_PARAMS,
  VN_UNIT_H,
  VN_UNIT_IN,
} from './graphValuePolicyNet';

/**
 * Abstract, game-agnostic hex-grid topology descriptor for the 4-Hop HexConv trunk.
 * Consumers supply their own board graph without embedding any copyrighted map data.
 */
export interface AbstractHexTopology {
  /** Number of playable hex nodes (e.g. 252). */
  readonly numHexes: number;
  /** Adjacency list per hex index (each entry contains neighbor indices in [0, numHexes)). */
  readonly neighbors: readonly (readonly number[])[];
  /** Optional map from hex string ID to compact node index in [0, numHexes). */
  readonly idToIndex: Readonly<Record<string, number>>;
  /** Optional indices of key objective/VP hexes used for objective-focused pooling. */
  readonly vpHexIndices?: readonly number[];
}

// ============================================================================
// Exact v9.0 Parameter Layout (173,358 params total, bit-exact with Rust/PyTorch)
//   [0 .. 97,419)       : v4.5 Unit-Graph Self-Attention + Value MLP + RED/BLUE Policy Heads
//   [97,419 .. 97,644)  : Dual-Head Hazard (+225 -> 97,644)
//   [97,644 .. 104,214) : v7.0 Depthwise-Separable 3-Hop HexConv (+6,570 -> 104,214)
//   [104,214 .. 111,258): v8.0 4th-Hop HexConv + Spatial Policy (+7,044 -> 111,258)
//   [111,258 .. 173,358): v9.0 2-Layer Pre-RMSNorm Entity Transformer + Cross SpatialPolicy (+62,100 -> 173,358)
// ============================================================================

export const V9_HEX_IN = 22;
export const V9_HEX_H1 = 16;
export const V9_HEX_H2 = 24;
export const V9_HEX_POOL = 4 * V9_HEX_H2; // 96
const HEX_MLP_H = 48;
const HEX4_MLP_H = 32;

const SPOL_IN = 2 * V9_HEX_H2; // 48
const SPOL_H = 32;

const TR_CTX_LEN = 8;
const TR_IN = VN_UNIT_IN + TR_CTX_LEN; // 28
const TR_D = 48;
const TR_HEADS = 4;
const TR_HD = TR_D / TR_HEADS; // 12
const TR_FFN = 96;
const TR_LAYERS = 2;
const TR_POOL = 4 * TR_D; // 192
const TR_READ_H = 64;
const TR_LAYER_SIZE =
  TR_D + 4 * (TR_D * TR_D + TR_D) + TR_D + (TR_FFN * TR_D + TR_FFN) + (TR_D * TR_FFN + TR_D); // 18,864

const SP9_IN = 2 * V9_HEX_H2 + VN_POLICY_IN; // 80
const SP9_H = 64;

// Dual-Head Hazard offsets (97,644)
const OFF_HAZ_SKIP = VN_TOTAL_PARAMS;
const OFF_HAZ_W3 = OFF_HAZ_SKIP + VN_INPUT_SIZE;
const OFF_HAZ_B3 = OFF_HAZ_W3 + VN_H2_SIZE;
export const VN_DUAL_TOTAL_PARAMS = OFF_HAZ_B3 + 1; // 97,644

// v7.0 3-Hop HexConv offsets (104,214)
const OFF_HC_IN_W = VN_DUAL_TOTAL_PARAMS;
const OFF_HC_IN_B = OFF_HC_IN_W + V9_HEX_H1 * V9_HEX_IN;
const OFF_HC_D1 = OFF_HC_IN_B + V9_HEX_H1;
const OFF_HC_PW1_W = OFF_HC_D1 + 3 * V9_HEX_H1;
const OFF_HC_PW1_B = OFF_HC_PW1_W + V9_HEX_H1 * V9_HEX_H1;
const OFF_HC_D2 = OFF_HC_PW1_B + V9_HEX_H1;
const OFF_HC_PW2_W = OFF_HC_D2 + 3 * V9_HEX_H1;
const OFF_HC_PW2_B = OFF_HC_PW2_W + V9_HEX_H2 * V9_HEX_H1;
const OFF_HC_D3 = OFF_HC_PW2_B + V9_HEX_H2;
const OFF_HC_PW3_W = OFF_HC_D3 + 3 * V9_HEX_H2;
const OFF_HC_PW3_B = OFF_HC_PW3_W + V9_HEX_H2 * V9_HEX_H2;
const OFF_HMLP_W1 = OFF_HC_PW3_B + V9_HEX_H2;
const OFF_HMLP_B1 = OFF_HMLP_W1 + HEX_MLP_H * V9_HEX_POOL;
const OFF_HMLP_W2V = OFF_HMLP_B1 + HEX_MLP_H;
const OFF_HMLP_B2V = OFF_HMLP_W2V + HEX_MLP_H;
const OFF_HMLP_W2H = OFF_HMLP_B2V + 1;
const OFF_HMLP_B2H = OFF_HMLP_W2H + HEX_MLP_H;
export const VN_HEX_TOTAL_PARAMS = OFF_HMLP_B2H + 1; // 104,214

// v8.0 4th-Hop HexConv + Spatial Policy offsets (111,258)
const OFF_HC_D4 = VN_HEX_TOTAL_PARAMS;
const OFF_HC_PW4_W = OFF_HC_D4 + 3 * V9_HEX_H2;
const OFF_HC_PW4_B = OFF_HC_PW4_W + V9_HEX_H2 * V9_HEX_H2;
const OFF_H4MLP_W1 = OFF_HC_PW4_B + V9_HEX_H2;
const OFF_H4MLP_B1 = OFF_H4MLP_W1 + HEX4_MLP_H * V9_HEX_POOL;
const OFF_H4MLP_W2V = OFF_H4MLP_B1 + HEX4_MLP_H;
const OFF_H4MLP_B2V = OFF_H4MLP_W2V + HEX4_MLP_H;
const OFF_H4MLP_W2H = OFF_H4MLP_B2V + 1;
const OFF_H4MLP_B2H = OFF_H4MLP_W2H + HEX4_MLP_H;
const OFF_RED_SPW1 = OFF_H4MLP_B2H + 1;
const OFF_RED_SPB1 = OFF_RED_SPW1 + SPOL_H * SPOL_IN;
const OFF_RED_SPW2 = OFF_RED_SPB1 + SPOL_H;
const OFF_RED_SPB2 = OFF_RED_SPW2 + SPOL_H;
const OFF_BLUE_SPW1 = OFF_RED_SPB2 + 1;
const OFF_BLUE_SPB1 = OFF_BLUE_SPW1 + SPOL_H * SPOL_IN;
const OFF_BLUE_SPW2 = OFF_BLUE_SPB1 + SPOL_H;
const OFF_BLUE_SPB2 = OFF_BLUE_SPW2 + SPOL_H;
export const VN_V8_TOTAL_PARAMS = OFF_BLUE_SPB2 + 1; // 111,258

// v9.0 2-Layer Entity Transformer + Cross Spatial Policy offsets (173,358)
const OFF_TR_IN_W = VN_V8_TOTAL_PARAMS;
const OFF_TR_IN_B = OFF_TR_IN_W + TR_D * TR_IN;
const OFF_TR_LAYERS = OFF_TR_IN_B + TR_D;
const OFF_TR_FC1_W = OFF_TR_LAYERS + TR_LAYERS * TR_LAYER_SIZE;
const OFF_TR_FC1_B = OFF_TR_FC1_W + TR_READ_H * TR_POOL;
const OFF_TR_W2V = OFF_TR_FC1_B + TR_READ_H;
const OFF_TR_B2V = OFF_TR_W2V + TR_READ_H;
const OFF_TR_W2H = OFF_TR_B2V + 1;
const OFF_TR_B2H = OFF_TR_W2H + TR_READ_H;
const OFF_RED_SP9_W1 = OFF_TR_B2H + 1;
const OFF_RED_SP9_B1 = OFF_RED_SP9_W1 + SP9_H * SP9_IN;
const OFF_RED_SP9_W2 = OFF_RED_SP9_B1 + SP9_H;
const OFF_RED_SP9_B2 = OFF_RED_SP9_W2 + SP9_H;
const OFF_BLUE_SP9_W1 = OFF_RED_SP9_B2 + 1;
const OFF_BLUE_SP9_B1 = OFF_BLUE_SP9_W1 + SP9_H * SP9_IN;
const OFF_BLUE_SP9_W2 = OFF_BLUE_SP9_B1 + SP9_H;
const OFF_BLUE_SP9_B2 = OFF_BLUE_SP9_W2 + SP9_H;
export const VN_V9_TOTAL_PARAMS = OFF_BLUE_SP9_B2 + 1; // 173,358

export interface V9Scratch {
  numHexes: number;
  mlpIn: Float32Array;
  unitF32: Float32Array;
  unitEmb: Float32Array;
  q: Float32Array;
  k: Float32Array;
  v: Float32Array;
  attnCtx: Float32Array;
  unitOut: Float32Array;
  relBucket: Uint8Array;
  attnLogit: Float32Array;
  h1: Float32Array;
  h2: Float32Array;
  hexX0: Float32Array;
  hexX1: Float32Array;
  hexX2: Float32Array;
  hexX3: Float32Array;
  hexX4: Float32Array;
  trX: Float32Array;
  trNorm: Float32Array;
  meanNb16: Float32Array;
  maxNb16: Float32Array;
  g16: Float32Array;
  meanNb24: Float32Array;
  maxNb24: Float32Array;
  g24: Float32Array;
  gMean: Float32Array;
  gMax: Float32Array;
  actSum: Float32Array;
  pooled96: Float32Array;
  tok28: Float32Array;
  ffH96: Float32Array;
  pMean: Float32Array;
  pMax: Float32Array;
  kMean: Float32Array;
  kMax: Float32Array;
  trPool192: Float32Array;
  spIn48: Float32Array;
  sp9In80: Float32Array;
  mf32: Float32Array;
}

export function createV9Scratch(numHexes = 252): V9Scratch {
  return {
    numHexes,
    mlpIn: new Float32Array(VN_MLP_IN),
    unitF32: new Float32Array(VN_MAX_UNITS * VN_UNIT_IN),
    unitEmb: new Float32Array(VN_MAX_UNITS * VN_UNIT_H),
    q: new Float32Array(VN_MAX_UNITS * VN_UNIT_H),
    k: new Float32Array(VN_MAX_UNITS * VN_UNIT_H),
    v: new Float32Array(VN_MAX_UNITS * VN_UNIT_H),
    attnCtx: new Float32Array(VN_MAX_UNITS * VN_UNIT_H),
    unitOut: new Float32Array(VN_MAX_UNITS * VN_UNIT_H),
    relBucket: new Uint8Array(VN_MAX_UNITS * VN_MAX_UNITS),
    attnLogit: new Float32Array(VN_MAX_UNITS),
    h1: new Float32Array(VN_H1_SIZE),
    h2: new Float32Array(VN_H2_SIZE),
    hexX0: new Float32Array(numHexes * V9_HEX_H1),
    hexX1: new Float32Array(numHexes * V9_HEX_H1),
    hexX2: new Float32Array(numHexes * V9_HEX_H2),
    hexX3: new Float32Array(numHexes * V9_HEX_H2),
    hexX4: new Float32Array(numHexes * V9_HEX_H2),
    trX: new Float32Array(VN_MAX_UNITS * TR_D),
    trNorm: new Float32Array(VN_MAX_UNITS * TR_D),
    meanNb16: new Float32Array(V9_HEX_H1),
    maxNb16: new Float32Array(V9_HEX_H1),
    g16: new Float32Array(V9_HEX_H1),
    meanNb24: new Float32Array(V9_HEX_H2),
    maxNb24: new Float32Array(V9_HEX_H2),
    g24: new Float32Array(V9_HEX_H2),
    gMean: new Float32Array(V9_HEX_H2),
    gMax: new Float32Array(V9_HEX_H2),
    actSum: new Float32Array(V9_HEX_H2),
    pooled96: new Float32Array(V9_HEX_POOL),
    tok28: new Float32Array(TR_IN),
    ffH96: new Float32Array(TR_FFN),
    pMean: new Float32Array(TR_D),
    pMax: new Float32Array(TR_D),
    kMean: new Float32Array(TR_D),
    kMax: new Float32Array(TR_D),
    trPool192: new Float32Array(TR_POOL),
    spIn48: new Float32Array(SPOL_IN),
    sp9In80: new Float32Array(SP9_IN),
    mf32: new Float32Array(VN_POLICY_IN),
  };
}

function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

function softplus(x: number): number {
  return x > 20 ? x : Math.log(1 + Math.exp(x));
}

function unitPairRelBucketF32(unitFlat: Float32Array, i: number, j: number): number {
  const oi = i * VN_UNIT_IN;
  const oj = j * VN_UNIT_IN;
  const sameFac = unitFlat[oi] * unitFlat[oj] > 0 ? 0 : 5;
  const dc = Math.abs(unitFlat[oi + 16] - unitFlat[oj + 16]) * 8;
  const dr = Math.abs(unitFlat[oi + 17] - unitFlat[oj + 17]) * 9;
  const d = Math.max(dc, dr, (dc + dr) * 0.65);
  const bucket = d < 1.35 ? 0 : d < 2.4 ? 1 : d < 3.6 ? 2 : d < 5.5 ? 3 : 4;
  return sameFac + bucket;
}

function hexSpatialForward(
  params: ArrayLike<number>,
  hexFeat: ArrayLike<number>,
  topology: AbstractHexTopology,
  sc: V9Scratch,
): [number, number] {
  const nHex = topology.numHexes;
  const vpIdx = topology.vpHexIndices ?? [];
  const x0 = sc.hexX0;
  const x1 = sc.hexX1;
  const x2 = sc.hexX2;
  const x3 = sc.hexX3;
  const x4 = sc.hexX4;
  const mean16 = sc.meanNb16;
  const max16 = sc.maxNb16;
  const g16 = sc.g16;
  const mean24 = sc.meanNb24;
  const max24 = sc.maxNb24;
  const g24 = sc.g24;

  // 0. Input projection: 22 -> 16 (SiLU)
  for (let h = 0; h < nHex; h++) {
    const iOff = h * V9_HEX_IN;
    const oOff = h * V9_HEX_H1;
    for (let c = 0; c < V9_HEX_H1; c++) {
      let s = params[OFF_HC_IN_B + c];
      const wOff = OFF_HC_IN_W + c * V9_HEX_IN;
      for (let k = 0; k < V9_HEX_IN; k++) s += params[wOff + k] * hexFeat[iOff + k];
      x0[oOff + c] = silu(s);
    }
  }

  // 1. Hop 1: 16 -> 16 + residual
  const d1s = OFF_HC_D1;
  const d1m = OFF_HC_D1 + V9_HEX_H1;
  const d1x = OFF_HC_D1 + 2 * V9_HEX_H1;
  for (let h = 0; h < nHex; h++) {
    mean16.fill(0);
    max16.fill(-1e30);
    const nbs = topology.neighbors[h];
    for (let ni = 0; ni < nbs.length; ni++) {
      const nOff = nbs[ni] * V9_HEX_H1;
      for (let c = 0; c < V9_HEX_H1; c++) {
        const v = x0[nOff + c];
        mean16[c] += v;
        if (v > max16[c]) max16[c] = v;
      }
    }
    const invDeg = 1 / Math.max(1, nbs.length);
    const hOff = h * V9_HEX_H1;
    for (let c = 0; c < V9_HEX_H1; c++) {
      const mx = nbs.length > 0 ? max16[c] : 0;
      g16[c] = x0[hOff + c] * params[d1s + c] + mean16[c] * invDeg * params[d1m + c] + mx * params[d1x + c];
    }
    for (let c = 0; c < V9_HEX_H1; c++) {
      let s = params[OFF_HC_PW1_B + c];
      const wOff = OFF_HC_PW1_W + c * V9_HEX_H1;
      for (let k = 0; k < V9_HEX_H1; k++) s += params[wOff + k] * g16[k];
      x1[hOff + c] = x0[hOff + c] + silu(s);
    }
  }

  // 2. Hop 2: 16 -> 24
  const d2s = OFF_HC_D2;
  const d2m = OFF_HC_D2 + V9_HEX_H1;
  const d2x = OFF_HC_D2 + 2 * V9_HEX_H1;
  for (let h = 0; h < nHex; h++) {
    mean16.fill(0);
    max16.fill(-1e30);
    const nbs = topology.neighbors[h];
    for (let ni = 0; ni < nbs.length; ni++) {
      const nOff = nbs[ni] * V9_HEX_H1;
      for (let c = 0; c < V9_HEX_H1; c++) {
        const v = x1[nOff + c];
        mean16[c] += v;
        if (v > max16[c]) max16[c] = v;
      }
    }
    const invDeg = 1 / Math.max(1, nbs.length);
    const hOff = h * V9_HEX_H1;
    for (let c = 0; c < V9_HEX_H1; c++) {
      const mx = nbs.length > 0 ? max16[c] : 0;
      g16[c] = x1[hOff + c] * params[d2s + c] + mean16[c] * invDeg * params[d2m + c] + mx * params[d2x + c];
    }
    const oOff = h * V9_HEX_H2;
    for (let c = 0; c < V9_HEX_H2; c++) {
      let s = params[OFF_HC_PW2_B + c];
      const wOff = OFF_HC_PW2_W + c * V9_HEX_H1;
      for (let k = 0; k < V9_HEX_H1; k++) s += params[wOff + k] * g16[k];
      x2[oOff + c] = silu(s);
    }
  }

  // 3. Hop 3: 24 -> 24 + residual + 4-scale pool
  const d3s = OFF_HC_D3;
  const d3m = OFF_HC_D3 + V9_HEX_H2;
  const d3x = OFF_HC_D3 + 2 * V9_HEX_H2;
  const gMean = sc.gMean;
  const gMax = sc.gMax;
  const actSum = sc.actSum;
  gMean.fill(0);
  gMax.fill(-1e30);
  actSum.fill(0);
  let actCnt = 0;

  for (let h = 0; h < nHex; h++) {
    mean24.fill(0);
    max24.fill(-1e30);
    const nbs = topology.neighbors[h];
    for (let ni = 0; ni < nbs.length; ni++) {
      const nOff = nbs[ni] * V9_HEX_H2;
      for (let c = 0; c < V9_HEX_H2; c++) {
        const v = x2[nOff + c];
        mean24[c] += v;
        if (v > max24[c]) max24[c] = v;
      }
    }
    const invDeg = 1 / Math.max(1, nbs.length);
    const hOff = h * V9_HEX_H2;
    for (let c = 0; c < V9_HEX_H2; c++) {
      const mx = nbs.length > 0 ? max24[c] : 0;
      g24[c] = x2[hOff + c] * params[d3s + c] + mean24[c] * invDeg * params[d3m + c] + mx * params[d3x + c];
    }
    const isAct = hexFeat[h * V9_HEX_IN + 11] + hexFeat[h * V9_HEX_IN + 16] > 1e-4;
    if (isAct) actCnt++;
    for (let c = 0; c < V9_HEX_H2; c++) {
      let s = params[OFF_HC_PW3_B + c];
      const wOff = OFF_HC_PW3_W + c * V9_HEX_H2;
      for (let k = 0; k < V9_HEX_H2; k++) s += params[wOff + k] * g24[k];
      const v = x2[hOff + c] + silu(s);
      x3[hOff + c] = v;
      gMean[c] += v;
      if (v > gMax[c]) gMax[c] = v;
      if (isAct) actSum[c] += v;
    }
  }

  const pooled = sc.pooled96;
  const invNh = 1 / Math.max(1, nHex);
  const invVp = vpIdx.length > 0 ? 1 / vpIdx.length : 0;
  const invAct = actCnt > 0.5 ? 1 / actCnt : 0;
  for (let c = 0; c < V9_HEX_H2; c++) {
    pooled[c] = gMean[c] * invNh;
    pooled[V9_HEX_H2 + c] = gMax[c];
    let vpS = 0;
    for (let vi = 0; vi < vpIdx.length; vi++) vpS += x3[vpIdx[vi] * V9_HEX_H2 + c];
    pooled[2 * V9_HEX_H2 + c] = vpS * invVp;
    pooled[3 * V9_HEX_H2 + c] = actSum[c] * invAct;
  }

  let dv = params[OFF_HMLP_B2V];
  let dh = params[OFF_HMLP_B2H];
  for (let i = 0; i < HEX_MLP_H; i++) {
    let s = params[OFF_HMLP_B1 + i];
    const wOff = OFF_HMLP_W1 + i * V9_HEX_POOL;
    for (let k = 0; k < V9_HEX_POOL; k++) s += params[wOff + k] * pooled[k];
    const act = silu(s);
    dv += params[OFF_HMLP_W2V + i] * act;
    dh += params[OFF_HMLP_W2H + i] * act;
  }

  // 4. Optional v8.0 4th-Hop HexConv
  if (params.length >= VN_V8_TOTAL_PARAMS) {
    const d4s = OFF_HC_D4;
    const d4m = OFF_HC_D4 + V9_HEX_H2;
    const d4x = OFF_HC_D4 + 2 * V9_HEX_H2;
    gMean.fill(0);
    gMax.fill(-1e30);
    actSum.fill(0);

    for (let h = 0; h < nHex; h++) {
      mean24.fill(0);
      max24.fill(-1e30);
      const nbs = topology.neighbors[h];
      for (let ni = 0; ni < nbs.length; ni++) {
        const nOff = nbs[ni] * V9_HEX_H2;
        for (let c = 0; c < V9_HEX_H2; c++) {
          const v = x3[nOff + c];
          mean24[c] += v;
          if (v > max24[c]) max24[c] = v;
        }
      }
      const invDeg = 1 / Math.max(1, nbs.length);
      const hOff = h * V9_HEX_H2;
      for (let c = 0; c < V9_HEX_H2; c++) {
        const mx = nbs.length > 0 ? max24[c] : 0;
        g24[c] = x3[hOff + c] * params[d4s + c] + mean24[c] * invDeg * params[d4m + c] + mx * params[d4x + c];
      }
      const isAct = hexFeat[h * V9_HEX_IN + 11] + hexFeat[h * V9_HEX_IN + 16] > 1e-4;
      for (let c = 0; c < V9_HEX_H2; c++) {
        let s = params[OFF_HC_PW4_B + c];
        const wOff = OFF_HC_PW4_W + c * V9_HEX_H2;
        for (let k = 0; k < V9_HEX_H2; k++) s += params[wOff + k] * g24[k];
        const v = x3[hOff + c] + silu(s);
        x4[hOff + c] = v;
        gMean[c] += v;
        if (v > gMax[c]) gMax[c] = v;
        if (isAct) actSum[c] += v;
      }
    }
    for (let c = 0; c < V9_HEX_H2; c++) {
      pooled[c] = gMean[c] * invNh;
      pooled[V9_HEX_H2 + c] = gMax[c];
      let vpS = 0;
      for (let vi = 0; vi < vpIdx.length; vi++) vpS += x4[vpIdx[vi] * V9_HEX_H2 + c];
      pooled[2 * V9_HEX_H2 + c] = vpS * invVp;
      pooled[3 * V9_HEX_H2 + c] = actSum[c] * invAct;
    }
    dv += params[OFF_H4MLP_B2V];
    dh += params[OFF_H4MLP_B2H];
    for (let i = 0; i < HEX4_MLP_H; i++) {
      let s = params[OFF_H4MLP_B1 + i];
      const wOff = OFF_H4MLP_W1 + i * V9_HEX_POOL;
      for (let k = 0; k < V9_HEX_POOL; k++) s += params[wOff + k] * pooled[k];
      const act = silu(s);
      dv += params[OFF_H4MLP_W2V + i] * act;
      dh += params[OFF_H4MLP_W2H + i] * act;
    }
  }

  return [dv, dh];
}

/**
 * Computes the 4-Hop HexConv spatial embedding tensor `sc.hexX4` (`numHexes × 24`)
 * over an arbitrary `AbstractHexTopology`.
 */
export function computeHexX4V9(
  params: ArrayLike<number>,
  hexFeat: ArrayLike<number>,
  topology: AbstractHexTopology,
  sc: V9Scratch,
): void {
  hexSpatialForward(params, hexFeat, topology, sc);
}

function entityTransformerForward(
  params: ArrayLike<number>,
  numUnits: number,
  sc: V9Scratch,
): [number, number] {
  const nu = Math.min(numUnits, VN_MAX_UNITS);
  if (nu === 0) {
    let dv = params[OFF_TR_B2V];
    let dh = params[OFF_TR_B2H];
    for (let i = 0; i < TR_READ_H; i++) {
      const act = silu(params[OFF_TR_FC1_B + i]);
      dv += params[OFF_TR_W2V + i] * act;
      dh += params[OFF_TR_W2H + i] * act;
    }
    return [dv, dh];
  }

  const tok = sc.tok28;
  tok[VN_UNIT_IN + 0] = sc.mlpIn[0];
  tok[VN_UNIT_IN + 1] = sc.mlpIn[1];
  tok[VN_UNIT_IN + 2] = sc.mlpIn[93];
  tok[VN_UNIT_IN + 3] = sc.mlpIn[123];
  tok[VN_UNIT_IN + 4] = sc.mlpIn[124];
  tok[VN_UNIT_IN + 5] = sc.mlpIn[125];
  tok[VN_UNIT_IN + 6] = sc.mlpIn[126];
  tok[VN_UNIT_IN + 7] = sc.mlpIn[127];

  const trX = sc.trX;
  const trNorm = sc.trNorm;
  const unitF32 = sc.unitF32;

  for (let u = 0; u < nu; u++) {
    const uOff = u * VN_UNIT_IN;
    for (let k = 0; k < VN_UNIT_IN; k++) tok[k] = unitF32[uOff + k];
    const dst = u * TR_D;
    for (let c = 0; c < TR_D; c++) {
      let s = params[OFF_TR_IN_B + c];
      const wOff = OFF_TR_IN_W + c * TR_IN;
      for (let k = 0; k < TR_IN; k++) s += params[wOff + k] * tok[k];
      trX[dst + c] = silu(s);
    }
  }

  const invD = 1 / TR_D;
  const invSqrtHd = 1 / Math.sqrt(TR_HD);
  const q = sc.q;
  const kBuf = sc.k;
  const vBuf = sc.v;
  const attnCtx = sc.attnCtx;
  const attnLogit = sc.attnLogit;
  const ffH = sc.ffH96;

  for (let layer = 0; layer < TR_LAYERS; layer++) {
    const lOff = OFF_TR_LAYERS + layer * TR_LAYER_SIZE;
    const offN1 = lOff;
    const offWqw = offN1 + TR_D;
    const offWqb = offWqw + TR_D * TR_D;
    const offWkw = offWqb + TR_D;
    const offWkb = offWkw + TR_D * TR_D;
    const offWvw = offWkb + TR_D;
    const offWvb = offWvw + TR_D * TR_D;
    const offWow = offWvb + TR_D;
    const offWob = offWow + TR_D * TR_D;
    const offN2 = offWob + TR_D;
    const offFf1w = offN2 + TR_D;
    const offFf1b = offFf1w + TR_FFN * TR_D;
    const offFf2w = offFf1b + TR_FFN;
    const offFf2b = offFf2w + TR_D * TR_FFN;

    for (let u = 0; u < nu; u++) {
      const off = u * TR_D;
      let ss = 0;
      for (let c = 0; c < TR_D; c++) {
        const x = trX[off + c];
        ss += x * x;
      }
      const invR = 1 / Math.sqrt(ss * invD + 1e-5);
      for (let c = 0; c < TR_D; c++) trNorm[off + c] = trX[off + c] * invR * params[offN1 + c];
      for (let c = 0; c < TR_D; c++) {
        let sq = params[offWqb + c];
        let sk = params[offWkb + c];
        let sv = params[offWvb + c];
        const rq = offWqw + c * TR_D;
        const rk = offWkw + c * TR_D;
        const rv = offWvw + c * TR_D;
        for (let j = 0; j < TR_D; j++) {
          const xn = trNorm[off + j];
          sq += params[rq + j] * xn;
          sk += params[rk + j] * xn;
          sv += params[rv + j] * xn;
        }
        q[off + c] = sq;
        kBuf[off + c] = sk;
        vBuf[off + c] = sv;
      }
    }

    for (let u = 0; u < nu; u++) {
      const uOff = u * TR_D;
      for (let h = 0; h < TR_HEADS; h++) {
        const hOff = h * TR_HD;
        const qBase = uOff + hOff;
        let maxLg = -1e30;
        for (let j = 0; j < nu; j++) {
          const kBase = j * TR_D + hOff;
          let lg = 0;
          for (let d = 0; d < TR_HD; d++) lg += q[qBase + d] * kBuf[kBase + d];
          lg *= invSqrtHd;
          attnLogit[j] = lg;
          if (lg > maxLg) maxLg = lg;
        }
        let wSum = 0;
        for (let j = 0; j < nu; j++) {
          const w = Math.exp(attnLogit[j] - maxLg);
          attnLogit[j] = w;
          wSum += w;
        }
        const invW = 1 / Math.max(1e-12, wSum);
        for (let d = 0; d < TR_HD; d++) attnCtx[qBase + d] = 0;
        for (let j = 0; j < nu; j++) {
          const w = attnLogit[j] * invW;
          const vBase = j * TR_D + hOff;
          for (let d = 0; d < TR_HD; d++) attnCtx[qBase + d] += w * vBuf[vBase + d];
        }
      }
    }

    for (let u = 0; u < nu; u++) {
      const off = u * TR_D;
      for (let c = 0; c < TR_D; c++) {
        let s = params[offWob + c];
        const ro = offWow + c * TR_D;
        for (let j = 0; j < TR_D; j++) s += params[ro + j] * attnCtx[off + j];
        trX[off + c] += s;
      }
      let ss = 0;
      for (let c = 0; c < TR_D; c++) {
        const x = trX[off + c];
        ss += x * x;
      }
      const invR = 1 / Math.sqrt(ss * invD + 1e-5);
      for (let c = 0; c < TR_D; c++) trNorm[off + c] = trX[off + c] * invR * params[offN2 + c];
      for (let k = 0; k < TR_FFN; k++) {
        let s = params[offFf1b + k];
        const r1 = offFf1w + k * TR_D;
        for (let j = 0; j < TR_D; j++) s += params[r1 + j] * trNorm[off + j];
        ffH[k] = silu(s);
      }
      for (let c = 0; c < TR_D; c++) {
        let s = params[offFf2b + c];
        const r2 = offFf2w + c * TR_FFN;
        for (let k = 0; k < TR_FFN; k++) s += params[r2 + k] * ffH[k];
        trX[off + c] += s;
      }
    }
  }

  const pMean = sc.pMean;
  const pMax = sc.pMax;
  const kMean = sc.kMean;
  const kMax = sc.kMax;
  pMean.fill(0);
  pMax.fill(-1e30);
  kMean.fill(0);
  kMax.fill(-1e30);
  let pCnt = 0;
  let kCnt = 0;

  for (let u = 0; u < nu; u++) {
    const isRed = unitF32[u * VN_UNIT_IN] > 0;
    const off = u * TR_D;
    if (isRed) {
      pCnt++;
      for (let c = 0; c < TR_D; c++) {
        const v = trX[off + c];
        pMean[c] += v;
        if (v > pMax[c]) pMax[c] = v;
      }
    } else {
      kCnt++;
      for (let c = 0; c < TR_D; c++) {
        const v = trX[off + c];
        kMean[c] += v;
        if (v > kMax[c]) kMax[c] = v;
      }
    }
  }

  const pool = sc.trPool192;
  pool.fill(0);
  if (pCnt > 0.5) {
    const invP = 1 / pCnt;
    for (let c = 0; c < TR_D; c++) {
      pool[c] = pMean[c] * invP;
      pool[TR_D + c] = pMax[c];
    }
  }
  if (kCnt > 0.5) {
    const invK = 1 / kCnt;
    for (let c = 0; c < TR_D; c++) {
      pool[2 * TR_D + c] = kMean[c] * invK;
      pool[3 * TR_D + c] = kMax[c];
    }
  }

  let dv = params[OFF_TR_B2V];
  let dh = params[OFF_TR_B2H];
  for (let i = 0; i < TR_READ_H; i++) {
    let s = params[OFF_TR_FC1_B + i];
    const r = OFF_TR_FC1_W + i * TR_POOL;
    for (let k = 0; k < TR_POOL; k++) s += params[r + k] * pool[k];
    const act = silu(s);
    dv += params[OFF_TR_W2V + i] * act;
    dh += params[OFF_TR_W2H + i] * act;
  }
  return [dv, dh];
}

/**
 * Full v9.0 Dual-Head Forward Pass: returns `[valueRedPerspective, hazardOrNull]`.
 * Backward-compatible with 97,419-param v4.5 weights when `params.length < VN_DUAL_TOTAL_PARAMS`.
 */
export function valueNetForwardV9(
  params: ArrayLike<number>,
  features: ArrayLike<number>,
  unitFeatsFlat: ArrayLike<number>,
  numUnits: number,
  hexFeat: ArrayLike<number> | null,
  topology: AbstractHexTopology | null,
  sc: V9Scratch,
): [number, number | null] {
  const mlpIn = sc.mlpIn;
  let out = params[VN_OFF_B3];
  for (let i = 0; i < VN_INPUT_SIZE; i++) {
    const f = features[i];
    mlpIn[i] = f;
    out += params[VN_OFF_SKIP + i] * f;
  }
  for (let i = VN_INPUT_SIZE; i < VN_MLP_IN; i++) mlpIn[i] = 0;

  const nu = Math.min(numUnits, VN_MAX_UNITS);
  if (nu > 0) {
    const uFlat = sc.unitF32;
    for (let i = 0; i < nu * VN_UNIT_IN; i++) uFlat[i] = unitFeatsFlat[i];
    const unitEmb = sc.unitEmb;
    for (let u = 0; u < nu; u++) {
      const uo = u * VN_UNIT_IN;
      const eo = u * VN_UNIT_H;
      for (let h = 0; h < VN_UNIT_H; h++) {
        let s = params[VN_OFF_UB1 + h];
        const row = VN_OFF_UW1 + h * VN_UNIT_IN;
        for (let i = 0; i < VN_UNIT_IN; i++) s += params[row + i] * uFlat[uo + i];
        unitEmb[eo + h] = silu(s);
      }
    }

    const q = sc.q;
    const k = sc.k;
    const v = sc.v;
    for (let u = 0; u < nu; u++) {
      const eo = u * VN_UNIT_H;
      for (let h = 0; h < VN_UNIT_H; h++) {
        let sq = 0;
        let sk = 0;
        let sv = 0;
        const r = h * VN_UNIT_H;
        for (let i = 0; i < VN_UNIT_H; i++) {
          const e = unitEmb[eo + i];
          sq += params[VN_OFF_WQ + r + i] * e;
          sk += params[VN_OFF_WK + r + i] * e;
          sv += params[VN_OFF_WV + r + i] * e;
        }
        q[eo + h] = sq;
        k[eo + h] = sk;
        v[eo + h] = sv;
      }
    }

    for (let i = 0; i < nu; i++) {
      for (let j = 0; j < nu; j++) {
        sc.relBucket[i * nu + j] = unitPairRelBucketF32(uFlat, i, j);
      }
    }

    const invSqrt = 1 / Math.sqrt(VN_HEAD_DIM);
    const attnCtx = sc.attnCtx;
    const unitOut = sc.unitOut;
    const attnLogit = sc.attnLogit;
    for (let i = 0; i < nu; i++) {
      const io = i * VN_UNIT_H;
      for (let h = 0; h < VN_ATTN_HEADS; h++) {
        const ho = h * VN_HEAD_DIM;
        let maxLg = -1e30;
        for (let j = 0; j < nu; j++) {
          const jo = j * VN_UNIT_H;
          let dot = 0;
          for (let d = 0; d < VN_HEAD_DIM; d++) dot += q[io + ho + d] * k[jo + ho + d];
          const b = sc.relBucket[i * nu + j];
          const lg = dot * invSqrt + params[VN_OFF_REL + h * 10 + b];
          attnLogit[j] = lg;
          if (lg > maxLg) maxLg = lg;
        }
        let wSum = 0;
        for (let j = 0; j < nu; j++) {
          const w = Math.exp(attnLogit[j] - maxLg);
          attnLogit[j] = w;
          wSum += w;
        }
        const invW = 1 / Math.max(1e-12, wSum);
        for (let d = 0; d < VN_HEAD_DIM; d++) {
          let acc = 0;
          for (let j = 0; j < nu; j++) acc += attnLogit[j] * invW * v[j * VN_UNIT_H + ho + d];
          attnCtx[io + ho + d] = acc;
        }
      }
      for (let h = 0; h < VN_UNIT_H; h++) {
        let s = params[VN_OFF_BO + h];
        const row = VN_OFF_WO + h * VN_UNIT_H;
        for (let m = 0; m < VN_UNIT_H; m++) s += params[row + m] * attnCtx[io + m];
        unitOut[io + h] = unitEmb[io + h] + s;
      }
    }

    for (let h = 0; h < VN_ATTN_HEADS; h++) {
      const qOff = VN_OFF_UATTN + h * VN_UNIT_H;
      let maxLg = -1e30;
      for (let u = 0; u < nu; u++) {
        const eOff = u * VN_UNIT_H;
        let lg = 0;
        for (let d = 0; d < VN_UNIT_H; d++) lg += params[qOff + d] * unitOut[eOff + d];
        attnLogit[u] = lg;
        if (lg > maxLg) maxLg = lg;
      }
      let wSum = 0;
      for (let u = 0; u < nu; u++) {
        const w = Math.exp(attnLogit[u] - maxLg);
        attnLogit[u] = w;
        wSum += w;
      }
      const invW = 1 / Math.max(1e-12, wSum);
      const outOff = VN_INPUT_SIZE + h * VN_UNIT_H;
      for (let u = 0; u < nu; u++) {
        const w = attnLogit[u] * invW;
        const eOff = u * VN_UNIT_H;
        for (let d = 0; d < VN_UNIT_H; d++) mlpIn[outOff + d] += w * unitOut[eOff + d];
      }
    }
  }

  const h1 = sc.h1;
  const h2 = sc.h2;
  for (let i = 0; i < VN_H1_SIZE; i++) {
    let s = params[VN_OFF_B1 + i];
    const row = VN_OFF_W1 + i * VN_MLP_IN;
    for (let j = 0; j < VN_MLP_IN; j++) s += params[row + j] * mlpIn[j];
    h1[i] = silu(s);
  }
  for (let i = 0; i < VN_H2_SIZE; i++) {
    let s = params[VN_OFF_B2 + i];
    const row = VN_OFF_W2 + i * VN_H1_SIZE;
    for (let j = 0; j < VN_H1_SIZE; j++) s += params[row + j] * h1[j];
    const v = silu(s);
    h2[i] = v;
    out += params[VN_OFF_W3 + i] * v;
  }

  let hazRaw = 0;
  let hasDual = false;
  if (params.length >= VN_DUAL_TOTAL_PARAMS) {
    hasDual = true;
    hazRaw = params[OFF_HAZ_B3];
    for (let i = 0; i < VN_INPUT_SIZE; i++) hazRaw += params[OFF_HAZ_SKIP + i] * mlpIn[i];
    for (let i = 0; i < VN_H2_SIZE; i++) hazRaw += params[OFF_HAZ_W3 + i] * h2[i];
  }

  if (params.length >= VN_HEX_TOTAL_PARAMS && hexFeat && topology) {
    let [dv, dh] = hexSpatialForward(params, hexFeat, topology, sc);
    if (params.length >= VN_V9_TOTAL_PARAMS) {
      const [dvTr, dhTr] = entityTransformerForward(params, numUnits, sc);
      dv += dvTr;
      dh += dhTr;
    }
    return [out + dv, softplus(hazRaw + dh)];
  }

  return [out, hasDual ? softplus(hazRaw) : null];
}

/**
 * Symmetric Dual-Head Risk-Adjusted Value Combination:
 *   - Setup phases: `effLambda = 0` (pure positional value)
 *   - Turn 1: `effLambda = lambda * 0.2` (preserves decisive opening offensives)
 *   - Turn 2+: `effLambda = lambda`, penalizing predicted hazard above `thresh`
 */
export function combineDualHeadScore(
  valueRed: number,
  hazard: number | null,
  faction: Faction,
  dualLambda: number,
  dualThresh: number,
  turn: number,
  isSetupPhase = false,
): number {
  const signedV = faction === 'RED' ? valueRed : -valueRed;
  if (hazard === null || dualLambda <= 0 || isSetupPhase) return signedV;
  const effLam = turn <= 1 ? dualLambda * 0.2 : dualLambda;
  return hazard > dualThresh ? signedV - effLam * (hazard - dualThresh) : signedV;
}

/**
 * Spatial- & Move-Context-Conditioned Policy Head (supports v4.5, v8, and v9 weights).
 */
export function policyHeadForwardV9(
  params: ArrayLike<number>,
  moveFeat: ArrayLike<number>,
  hexX4: Float32Array | null,
  srcHexIdx: number,
  dstHexIdx: number,
  faction: Faction,
  sc: V9Scratch,
): number {
  const mf = sc.mf32;
  for (let i = 0; i < VN_POLICY_IN; i++) mf[i] = moveFeat[i];

  const isRed = faction === 'RED';
  const offW1 = isRed ? VN_OFF_RED_PW1 : VN_OFF_BLUE_PW1;
  const offB1 = isRed ? VN_OFF_RED_PB1 : VN_OFF_BLUE_PB1;
  const offW2 = isRed ? VN_OFF_RED_PW2 : VN_OFF_BLUE_PW2;
  const offB2 = isRed ? VN_OFF_RED_PB2 : VN_OFF_BLUE_PB2;

  let base = params[offB2];
  for (let h = 0; h < VN_POLICY_H; h++) {
    let s = params[offB1 + h];
    const row = offW1 + h * VN_POLICY_IN;
    for (let i = 0; i < VN_POLICY_IN; i++) s += params[row + i] * mf[i];
    base += params[offW2 + h] * silu(s);
  }

  if (params.length < VN_V8_TOTAL_PARAMS || !hexX4 || srcHexIdx < 0 || dstHexIdx < 0) {
    return base;
  }

  const sOff = srcHexIdx * V9_HEX_H2;
  const dOff = dstHexIdx * V9_HEX_H2;
  const spIn = sc.spIn48;
  for (let c = 0; c < V9_HEX_H2; c++) {
    const xd = hexX4[dOff + c];
    spIn[c] = xd;
    spIn[V9_HEX_H2 + c] = xd - hexX4[sOff + c];
  }

  const sw1 = isRed ? OFF_RED_SPW1 : OFF_BLUE_SPW1;
  const sb1 = isRed ? OFF_RED_SPB1 : OFF_BLUE_SPB1;
  const sw2 = isRed ? OFF_RED_SPW2 : OFF_BLUE_SPW2;
  const sb2 = isRed ? OFF_RED_SPB2 : OFF_BLUE_SPB2;
  let delta = params[sb2];
  for (let h = 0; h < SPOL_H; h++) {
    let s = params[sb1 + h];
    const row = sw1 + h * SPOL_IN;
    for (let i = 0; i < SPOL_IN; i++) s += params[row + i] * spIn[i];
    delta += params[sw2 + h] * silu(s);
  }

  if (params.length >= VN_V9_TOTAL_PARAMS) {
    const sp9In = sc.sp9In80;
    for (let i = 0; i < SPOL_IN; i++) sp9In[i] = spIn[i];
    for (let i = 0; i < VN_POLICY_IN; i++) sp9In[SPOL_IN + i] = mf[i];
    const s9w1 = isRed ? OFF_RED_SP9_W1 : OFF_BLUE_SP9_W1;
    const s9b1 = isRed ? OFF_RED_SP9_B1 : OFF_BLUE_SP9_B1;
    const s9w2 = isRed ? OFF_RED_SP9_W2 : OFF_BLUE_SP9_W2;
    const s9b2 = isRed ? OFF_RED_SP9_B2 : OFF_BLUE_SP9_B2;
    let d9 = params[s9b2];
    for (let h = 0; h < SP9_H; h++) {
      let s = params[s9b1 + h];
      const row = s9w1 + h * SP9_IN;
      for (let i = 0; i < SP9_IN; i++) s += params[row + i] * sp9In[i];
      d9 += params[s9w2 + h] * silu(s);
    }
    delta += d9;
  }

  return base + delta;
}
