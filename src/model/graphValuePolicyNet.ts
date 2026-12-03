import type { Faction } from '../env/wargameEnv';

/**
 * 97,419-Parameter Lightweight Unit-Graph Self-Attention + Dual-Head Network
 *
 * Architecture:
 *   Unit Encoder     : per active unit (20) -> 48 (SiLU)                            =  1,008 params
 *   Graph Self-Attn  : 4-head pairwise QK^T (d=48, 10-bucket rel bias) + O residual =  9,304 params
 *   4-Head Pooling   : 4-head attention pooling -> 192-dim dynamic graph context    =    192 params
 *   Value Head       : (128 + 192 = 320) -> 192 (SiLU) -> 96 (SiLU) -> 1 + 128 skip = 80,385 params
 *   RED Policy Head  : 32 -> 96 (SiLU) -> 1                                         =  3,265 params
 *   BLUE Policy Head : 32 -> 96 (SiLU) -> 1                                         =  3,265 params
 *   Total            : 97,419 params (~260 KB Int16 Base64, zero-dependency TS)
 */

export const VN_INPUT_SIZE = 128;
export const VN_UNIT_IN = 20;
export const VN_UNIT_H = 48;
export const VN_ATTN_HEADS = 4;
export const VN_HEAD_DIM = VN_UNIT_H / VN_ATTN_HEADS; // 12
export const VN_REL_BUCKETS = 10; // (sameFaction ? 0 : 5) + min(4, distBucket)
export const VN_GRAPH_OUT = VN_ATTN_HEADS * VN_UNIT_H; // 192
export const VN_MLP_IN = VN_INPUT_SIZE + VN_GRAPH_OUT; // 320
export const VN_MAX_UNITS = 36;

export const VN_H1_SIZE = 192;
export const VN_H2_SIZE = 96;

export const VN_POLICY_IN = 32;
export const VN_POLICY_H = 96;

export const VN_OFF_SKIP = 0;
export const VN_OFF_UW1 = VN_OFF_SKIP + VN_INPUT_SIZE;
export const VN_OFF_UB1 = VN_OFF_UW1 + VN_UNIT_H * VN_UNIT_IN;
export const VN_OFF_WQ = VN_OFF_UB1 + VN_UNIT_H;
export const VN_OFF_WK = VN_OFF_WQ + VN_UNIT_H * VN_UNIT_H;
export const VN_OFF_WV = VN_OFF_WK + VN_UNIT_H * VN_UNIT_H;
export const VN_OFF_WO = VN_OFF_WV + VN_UNIT_H * VN_UNIT_H;
export const VN_OFF_BO = VN_OFF_WO + VN_UNIT_H * VN_UNIT_H;
export const VN_OFF_REL = VN_OFF_BO + VN_UNIT_H;
export const VN_OFF_UATTN = VN_OFF_REL + VN_ATTN_HEADS * VN_REL_BUCKETS;
export const VN_OFF_W1 = VN_OFF_UATTN + VN_ATTN_HEADS * VN_UNIT_H;
export const VN_OFF_B1 = VN_OFF_W1 + VN_MLP_IN * VN_H1_SIZE;
export const VN_OFF_W2 = VN_OFF_B1 + VN_H1_SIZE;
export const VN_OFF_B2 = VN_OFF_W2 + VN_H1_SIZE * VN_H2_SIZE;
export const VN_OFF_W3 = VN_OFF_B2 + VN_H2_SIZE;
export const VN_OFF_B3 = VN_OFF_W3 + VN_H2_SIZE;

export const VN_OFF_RED_PW1 = VN_OFF_B3 + 1;
export const VN_OFF_RED_PB1 = VN_OFF_RED_PW1 + VN_POLICY_IN * VN_POLICY_H;
export const VN_OFF_RED_PW2 = VN_OFF_RED_PB1 + VN_POLICY_H;
export const VN_OFF_RED_PB2 = VN_OFF_RED_PW2 + VN_POLICY_H;

export const VN_OFF_BLUE_PW1 = VN_OFF_RED_PB2 + 1;
export const VN_OFF_BLUE_PB1 = VN_OFF_BLUE_PW1 + VN_POLICY_IN * VN_POLICY_H;
export const VN_OFF_BLUE_PW2 = VN_OFF_BLUE_PB1 + VN_POLICY_H;
export const VN_OFF_BLUE_PB2 = VN_OFF_BLUE_PW2 + VN_POLICY_H;
export const VN_TOTAL_PARAMS = VN_OFF_BLUE_PB2 + 1; // 97,419

export function silu(x: number): number {
  return x / (1 + Math.exp(-x));
}

export function siluGrad(x: number): number {
  const s = 1 / (1 + Math.exp(-x));
  return s * (1 + x * (1 - s));
}

/**
 * Computes one of 10 relation buckets between unit i and unit j:
 *   0..4 = same faction at distance buckets [0..1, 2, 3, 4..5, 6+]
 *   5..9 = opposing factions at distance buckets [0..1, 2, 3, 4..5, 6+]
 */
export function unitPairRelBucket(unitFlat: ArrayLike<number>, i: number, j: number): number {
  const oi = i * VN_UNIT_IN;
  const oj = j * VN_UNIT_IN;
  const sameFac = unitFlat[oi] * unitFlat[oj] > 0 ? 0 : 5;
  const dc = Math.abs(unitFlat[oi + 16] - unitFlat[oj + 16]) * 8;
  const dr = Math.abs(unitFlat[oi + 17] - unitFlat[oj + 17]) * 9;
  const d = Math.max(dc, dr, (dc + dr) * 0.65);
  const bucket = d < 1.35 ? 0 : d < 2.4 ? 1 : d < 3.6 ? 2 : d < 5.5 ? 3 : 4;
  return sameFac + bucket;
}

// Reusable zero-allocation inference scratch buffers
const mlpInBuf = new Float64Array(VN_MLP_IN);
const unitEmbBuf = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
const qBuf = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
const kBuf = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
const vBuf = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
const attnCtxBuf = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
const unitOutBuf = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
const relBucketBuf = new Int8Array(VN_MAX_UNITS * VN_MAX_UNITS);
const attnLogitBuf = new Float64Array(VN_MAX_UNITS);
const h1Buf = new Float64Array(VN_H1_SIZE);
const h2Buf = new Float64Array(VN_H2_SIZE);
const phBuf = new Float64Array(VN_POLICY_H);

/**
 * Zero-allocation forward pass for the Shared Value Head (RED perspective).
 */
export function valueNetForward(
  params: ArrayLike<number>,
  features: ArrayLike<number>,
  unitFeatsFlat?: ArrayLike<number>,
  numUnits = 0
): number {
  let out = params[VN_OFF_B3];
  for (let i = 0; i < VN_INPUT_SIZE; i++) {
    const f = features[i];
    mlpInBuf[i] = f;
    out += params[VN_OFF_SKIP + i] * f;
  }

  const nU = unitFeatsFlat ? Math.min(VN_MAX_UNITS, numUnits) : 0;
  for (let i = VN_INPUT_SIZE; i < VN_MLP_IN; i++) mlpInBuf[i] = 0;

  if (nU > 0 && unitFeatsFlat) {
    // 1. Unit Encoder: 20 -> 48 (SiLU)
    for (let u = 0; u < nU; u++) {
      const uOff = u * VN_UNIT_IN;
      const eOff = u * VN_UNIT_H;
      for (let h = 0; h < VN_UNIT_H; h++) {
        let s = params[VN_OFF_UB1 + h];
        const row = VN_OFF_UW1 + h * VN_UNIT_IN;
        for (let k = 0; k < VN_UNIT_IN; k++) s += params[row + k] * unitFeatsFlat[uOff + k];
        unitEmbBuf[eOff + h] = silu(s);
      }
    }

    // 2. Q, K, V projections (48 -> 48)
    for (let u = 0; u < nU; u++) {
      const eOff = u * VN_UNIT_H;
      for (let d = 0; d < VN_UNIT_H; d++) {
        let sq = 0;
        let sk = 0;
        let sv = 0;
        const rQ = VN_OFF_WQ + d * VN_UNIT_H;
        const rK = VN_OFF_WK + d * VN_UNIT_H;
        const rV = VN_OFF_WV + d * VN_UNIT_H;
        for (let j = 0; j < VN_UNIT_H; j++) {
          const x = unitEmbBuf[eOff + j];
          sq += params[rQ + j] * x;
          sk += params[rK + j] * x;
          sv += params[rV + j] * x;
        }
        qBuf[eOff + d] = sq;
        kBuf[eOff + d] = sk;
        vBuf[eOff + d] = sv;
      }
    }

    // 3. Multi-Head Pairwise Graph Self-Attention with Distance & Faction Relation Bias
    for (let i = 0; i < nU; i++) {
      const iRow = i * VN_MAX_UNITS;
      relBucketBuf[iRow + i] = 0;
      for (let j = i + 1; j < nU; j++) {
        const b = unitPairRelBucket(unitFeatsFlat, i, j);
        relBucketBuf[iRow + j] = b;
        relBucketBuf[j * VN_MAX_UNITS + i] = b;
      }
    }
    const invSqrtD = 1 / Math.sqrt(VN_HEAD_DIM);
    for (let i = 0; i < nU; i++) {
      const iOff = i * VN_UNIT_H;
      const iRow = i * VN_MAX_UNITS;
      for (let head = 0; head < VN_ATTN_HEADS; head++) {
        const hOff = head * VN_HEAD_DIM;
        const relOff = VN_OFF_REL + head * VN_REL_BUCKETS;
        let maxL = -Infinity;
        for (let j = 0; j < nU; j++) {
          const jOff = j * VN_UNIT_H;
          let dot = params[relOff + relBucketBuf[iRow + j]];
          for (let d = 0; d < VN_HEAD_DIM; d++) {
            dot += qBuf[iOff + hOff + d] * kBuf[jOff + hOff + d] * invSqrtD;
          }
          attnLogitBuf[j] = dot;
          if (dot > maxL) maxL = dot;
        }
        let expSum = 0;
        for (let j = 0; j < nU; j++) {
          const e = Math.exp(attnLogitBuf[j] - maxL);
          attnLogitBuf[j] = e;
          expSum += e;
        }
        const invSum = 1 / Math.max(1e-9, expSum);
        for (let d = 0; d < VN_HEAD_DIM; d++) {
          let acc = 0;
          for (let j = 0; j < nU; j++) {
            acc += attnLogitBuf[j] * invSum * vBuf[j * VN_UNIT_H + hOff + d];
          }
          attnCtxBuf[iOff + hOff + d] = acc;
        }
      }
      // Output projection + residual: h_i = u_i + SiLU(W_O * ctx_i + b_O)
      for (let d = 0; d < VN_UNIT_H; d++) {
        let s = params[VN_OFF_BO + d];
        const rO = VN_OFF_WO + d * VN_UNIT_H;
        for (let j = 0; j < VN_UNIT_H; j++) s += params[rO + j] * attnCtxBuf[iOff + j];
        unitOutBuf[iOff + d] = unitEmbBuf[iOff + d] + silu(s);
      }
    }

    // 4. 4-Head Attention Pooling -> 192-dim global spatial context
    for (let head = 0; head < VN_ATTN_HEADS; head++) {
      const aOff = VN_OFF_UATTN + head * VN_UNIT_H;
      let maxL = -Infinity;
      for (let u = 0; u < nU; u++) {
        const eOff = u * VN_UNIT_H;
        let dot = 0;
        for (let h = 0; h < VN_UNIT_H; h++) dot += params[aOff + h] * unitOutBuf[eOff + h];
        attnLogitBuf[u] = dot;
        if (dot > maxL) maxL = dot;
      }
      let expSum = 0;
      for (let u = 0; u < nU; u++) {
        const e = Math.exp(attnLogitBuf[u] - maxL);
        attnLogitBuf[u] = e;
        expSum += e;
      }
      const invSum = 1 / Math.max(1e-9, expSum);
      const outOff = VN_INPUT_SIZE + head * VN_UNIT_H;
      for (let u = 0; u < nU; u++) {
        const w = attnLogitBuf[u] * invSum;
        const eOff = u * VN_UNIT_H;
        for (let h = 0; h < VN_UNIT_H; h++) mlpInBuf[outOff + h] += w * unitOutBuf[eOff + h];
      }
    }
  }

  // 5. Value MLP: 320 -> 192 (SiLU) -> 96 (SiLU) -> 1
  for (let h = 0; h < VN_H1_SIZE; h++) {
    let sum = params[VN_OFF_B1 + h];
    const row = VN_OFF_W1 + h * VN_MLP_IN;
    for (let i = 0; i < VN_MLP_IN; i++) sum += params[row + i] * mlpInBuf[i];
    h1Buf[h] = silu(sum);
  }
  for (let h = 0; h < VN_H2_SIZE; h++) {
    let sum = params[VN_OFF_B2 + h];
    const row = VN_OFF_W2 + h * VN_H1_SIZE;
    for (let i = 0; i < VN_H1_SIZE; i++) sum += params[row + i] * h1Buf[i];
    const act = silu(sum);
    h2Buf[h] = act;
    out += params[VN_OFF_W3 + h] * act;
  }
  return out;
}

/**
 * Disjoint faction-specific Policy Head forward pass: 32 -> 96 (SiLU) -> 1.
 */
export function policyHeadForward(
  params: ArrayLike<number>,
  moveFeat: ArrayLike<number>,
  faction: Faction = 'RED'
): number {
  const offW1 = faction === 'RED' ? VN_OFF_RED_PW1 : VN_OFF_BLUE_PW1;
  const offB1 = faction === 'RED' ? VN_OFF_RED_PB1 : VN_OFF_BLUE_PB1;
  const offW2 = faction === 'RED' ? VN_OFF_RED_PW2 : VN_OFF_BLUE_PW2;
  const offB2 = faction === 'RED' ? VN_OFF_RED_PB2 : VN_OFF_BLUE_PB2;
  let out = params[offB2];
  for (let h = 0; h < VN_POLICY_H; h++) {
    let sum = params[offB1 + h];
    const row = offW1 + h * VN_POLICY_IN;
    for (let i = 0; i < VN_POLICY_IN; i++) sum += params[row + i] * moveFeat[i];
    const act = silu(sum);
    phBuf[h] = act;
    out += params[offW2 + h] * act;
  }
  return out;
}

/**
 * Deterministic pseudo-random clean initialization for training from scratch.
 */
export function createRandomInitParams(seed = 20260619): Float64Array {
  const p = new Float64Array(VN_TOTAL_PARAMS);
  let rng = seed >>> 0;
  const nextRand = () => {
    rng = (rng + 0x6d2b79f5) >>> 0;
    let t = Math.imul(rng ^ (rng >>> 15), 1 | rng);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (((t ^ (t >>> 14)) >>> 0) / 4294967296) * 2 - 1;
  };
  for (let i = VN_OFF_UW1; i < VN_OFF_UB1; i++) p[i] = nextRand() * 0.14;
  for (let i = VN_OFF_WQ; i < VN_OFF_BO; i++) p[i] = nextRand() * 0.10;
  for (let i = VN_OFF_REL; i < VN_OFF_UATTN; i++) p[i] = nextRand() * 0.08;
  for (let i = VN_OFF_UATTN; i < VN_OFF_W1; i++) p[i] = nextRand() * 0.14;
  for (let i = VN_OFF_W1; i < VN_OFF_B1; i++) p[i] = nextRand() * 0.045;
  for (let i = VN_OFF_W2; i < VN_OFF_B2; i++) p[i] = nextRand() * 0.05;
  for (let i = VN_OFF_W3; i < VN_OFF_B3; i++) p[i] = nextRand() * 0.02;
  for (let i = VN_OFF_RED_PW1; i < VN_OFF_RED_PB1; i++) p[i] = nextRand() * 0.08;
  for (let i = VN_OFF_RED_PW2; i < VN_OFF_RED_PB2; i++) p[i] = nextRand() * 0.05;
  for (let i = VN_OFF_BLUE_PW1; i < VN_OFF_BLUE_PB1; i++) p[i] = nextRand() * 0.08;
  for (let i = VN_OFF_BLUE_PW2; i < VN_OFF_BLUE_PB2; i++) p[i] = nextRand() * 0.05;
  return p;
}

/**
 * Exact analytical backpropagation for a single Value Head sample
 * with Huber-like gradient clipping (|dL/dout| <= 1 when useHuberClip=true).
 * Accumulates gradients into `grad` and returns `{ pred, sqErr }`.
 */
export function backpropValueSample(
  params: ArrayLike<number>,
  grad: Float64Array,
  feat: ArrayLike<number>,
  unitFlat: ArrayLike<number>,
  numUnits: number,
  target: number,
  weight = 1.0,
  useHuberClip = true,
  xOff = 0
): { pred: number; sqErr: number } {
  const mlpIn = new Float64Array(VN_MLP_IN);
  const uPre = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const uEmb = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const Q = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const K = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const V = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const saW = new Float64Array(VN_ATTN_HEADS * VN_MAX_UNITS * VN_MAX_UNITS);
  const saCtx = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const oPre = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const uOut = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const poolW = new Float64Array(VN_ATTN_HEADS * VN_MAX_UNITS);
  const z1 = new Float64Array(VN_H1_SIZE);
  const h1 = new Float64Array(VN_H1_SIZE);
  const z2 = new Float64Array(VN_H2_SIZE);
  const h2 = new Float64Array(VN_H2_SIZE);
  const dh1 = new Float64Array(VN_H1_SIZE);
  const dMlpIn = new Float64Array(VN_MLP_IN);
  const dUOut = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const dSaCtx = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const dUEmb = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const dQ = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const dK = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const dV = new Float64Array(VN_MAX_UNITS * VN_UNIT_H);
  const invSqrtD = 1 / Math.sqrt(VN_HEAD_DIM);

  let vSkip = 0;
  for (let i = 0; i < VN_INPUT_SIZE; i++) {
    const f = feat[xOff + i];
    mlpIn[i] = f;
    vSkip += params[VN_OFF_SKIP + i] * f;
  }

  const nU = Math.min(VN_MAX_UNITS, numUnits);
  if (nU > 0) {
    // 1. Unit Encoder
    for (let u = 0; u < nU; u++) {
      const uOff = u * VN_UNIT_IN;
      const eOff = u * VN_UNIT_H;
      for (let h = 0; h < VN_UNIT_H; h++) {
        let s = params[VN_OFF_UB1 + h];
        const row = VN_OFF_UW1 + h * VN_UNIT_IN;
        for (let k = 0; k < VN_UNIT_IN; k++) s += params[row + k] * unitFlat[uOff + k];
        uPre[eOff + h] = s;
        uEmb[eOff + h] = silu(s);
      }
    }
    // 2. Q, K, V
    for (let u = 0; u < nU; u++) {
      const eOff = u * VN_UNIT_H;
      for (let d = 0; d < VN_UNIT_H; d++) {
        let sq = 0;
        let sk = 0;
        let sv = 0;
        const rQ = VN_OFF_WQ + d * VN_UNIT_H;
        const rK = VN_OFF_WK + d * VN_UNIT_H;
        const rV = VN_OFF_WV + d * VN_UNIT_H;
        for (let j = 0; j < VN_UNIT_H; j++) {
          const x = uEmb[eOff + j];
          sq += params[rQ + j] * x;
          sk += params[rK + j] * x;
          sv += params[rV + j] * x;
        }
        Q[eOff + d] = sq;
        K[eOff + d] = sk;
        V[eOff + d] = sv;
      }
    }
    // 3. Pairwise Multi-Head Graph Self-Attention
    for (let i = 0; i < nU; i++) {
      const iOff = i * VN_UNIT_H;
      for (let head = 0; head < VN_ATTN_HEADS; head++) {
        const hOff = head * VN_HEAD_DIM;
        const relOff = VN_OFF_REL + head * VN_REL_BUCKETS;
        const wBase = (head * VN_MAX_UNITS + i) * VN_MAX_UNITS;
        let maxL = -Infinity;
        for (let j = 0; j < nU; j++) {
          const jOff = j * VN_UNIT_H;
          let dot = params[relOff + unitPairRelBucket(unitFlat, i, j)];
          for (let d = 0; d < VN_HEAD_DIM; d++) dot += Q[iOff + hOff + d] * K[jOff + hOff + d] * invSqrtD;
          saW[wBase + j] = dot;
          if (dot > maxL) maxL = dot;
        }
        let expSum = 0;
        for (let j = 0; j < nU; j++) {
          const e = Math.exp(saW[wBase + j] - maxL);
          saW[wBase + j] = e;
          expSum += e;
        }
        const invSum = 1 / Math.max(1e-9, expSum);
        for (let j = 0; j < nU; j++) saW[wBase + j] *= invSum;
        for (let d = 0; d < VN_HEAD_DIM; d++) {
          let acc = 0;
          for (let j = 0; j < nU; j++) acc += saW[wBase + j] * V[j * VN_UNIT_H + hOff + d];
          saCtx[iOff + hOff + d] = acc;
        }
      }
      for (let d = 0; d < VN_UNIT_H; d++) {
        let s = params[VN_OFF_BO + d];
        const rO = VN_OFF_WO + d * VN_UNIT_H;
        for (let j = 0; j < VN_UNIT_H; j++) s += params[rO + j] * saCtx[iOff + j];
        oPre[iOff + d] = s;
        uOut[iOff + d] = uEmb[iOff + d] + silu(s);
      }
    }
    // 4. 4-Head Attention Pooling
    for (let head = 0; head < VN_ATTN_HEADS; head++) {
      const aOff = VN_OFF_UATTN + head * VN_UNIT_H;
      const wOff = head * VN_MAX_UNITS;
      let maxL = -Infinity;
      for (let u = 0; u < nU; u++) {
        const eOff = u * VN_UNIT_H;
        let dot = 0;
        for (let h = 0; h < VN_UNIT_H; h++) dot += params[aOff + h] * uOut[eOff + h];
        poolW[wOff + u] = dot;
        if (dot > maxL) maxL = dot;
      }
      let expSum = 0;
      for (let u = 0; u < nU; u++) {
        const e = Math.exp(poolW[wOff + u] - maxL);
        poolW[wOff + u] = e;
        expSum += e;
      }
      const invSum = 1 / Math.max(1e-9, expSum);
      const outOff = VN_INPUT_SIZE + head * VN_UNIT_H;
      for (let u = 0; u < nU; u++) {
        const w = poolW[wOff + u] * invSum;
        poolW[wOff + u] = w;
        const eOff = u * VN_UNIT_H;
        for (let h = 0; h < VN_UNIT_H; h++) mlpIn[outOff + h] += w * uOut[eOff + h];
      }
    }
  }

  // 5. Value MLP
  let out = vSkip + params[VN_OFF_B3];
  for (let j = 0; j < VN_H1_SIZE; j++) {
    let s = params[VN_OFF_B1 + j];
    const row = VN_OFF_W1 + j * VN_MLP_IN;
    for (let i = 0; i < VN_MLP_IN; i++) s += params[row + i] * mlpIn[i];
    z1[j] = s;
    h1[j] = silu(s);
  }
  for (let k = 0; k < VN_H2_SIZE; k++) {
    let s = params[VN_OFF_B2 + k];
    const row = VN_OFF_W2 + k * VN_H1_SIZE;
    for (let j = 0; j < VN_H1_SIZE; j++) s += params[row + j] * h1[j];
    z2[k] = s;
    const a = silu(s);
    h2[k] = a;
    out += params[VN_OFF_W3 + k] * a;
  }

  const err = out - target;
  // Loss = 0.5 * err^2 -> dLoss/dout = err (optionally clipped for Huber robustness)
  const dOut = (useHuberClip ? Math.max(-1.0, Math.min(1.0, err)) : err) * weight;
  grad[VN_OFF_B3] += dOut;
  for (let i = 0; i < VN_INPUT_SIZE; i++) {
    grad[VN_OFF_SKIP + i] += dOut * feat[xOff + i];
  }

  for (let k = 0; k < VN_H2_SIZE; k++) {
    grad[VN_OFF_W3 + k] += dOut * h2[k];
    const dz2 = dOut * params[VN_OFF_W3 + k] * siluGrad(z2[k]);
    grad[VN_OFF_B2 + k] += dz2;
    const row = VN_OFF_W2 + k * VN_H1_SIZE;
    for (let j = 0; j < VN_H1_SIZE; j++) {
      grad[row + j] += dz2 * h1[j];
      dh1[j] += dz2 * params[row + j];
    }
  }

  for (let j = 0; j < VN_H1_SIZE; j++) {
    const dz1 = dh1[j] * siluGrad(z1[j]);
    grad[VN_OFF_B1 + j] += dz1;
    const row = VN_OFF_W1 + j * VN_MLP_IN;
    for (let i = 0; i < VN_MLP_IN; i++) {
      grad[row + i] += dz1 * mlpIn[i];
      if (i >= VN_INPUT_SIZE) dMlpIn[i] += dz1 * params[row + i];
    }
  }

  if (nU > 0) {
    // Backprop 4-Head Pooling
    for (let head = 0; head < VN_ATTN_HEADS; head++) {
      const aOff = VN_OFF_UATTN + head * VN_UNIT_H;
      const wOff = head * VN_MAX_UNITS;
      const outOff = VN_INPUT_SIZE + head * VN_UNIT_H;
      let weightedMean = 0;
      const dAlphas = new Float64Array(nU);
      for (let u = 0; u < nU; u++) {
        const eOff = u * VN_UNIT_H;
        let da = 0;
        const alpha = poolW[wOff + u];
        for (let h = 0; h < VN_UNIT_H; h++) {
          const dg = dMlpIn[outOff + h];
          da += dg * uOut[eOff + h];
          dUOut[eOff + h] += alpha * dg;
        }
        dAlphas[u] = da;
        weightedMean += alpha * da;
      }
      for (let u = 0; u < nU; u++) {
        const dLogit = poolW[wOff + u] * (dAlphas[u] - weightedMean);
        const eOff = u * VN_UNIT_H;
        for (let h = 0; h < VN_UNIT_H; h++) {
          grad[aOff + h] += dLogit * uOut[eOff + h];
          dUOut[eOff + h] += dLogit * params[aOff + h];
        }
      }
    }

    // Backprop Output Projection + Residual
    for (let i = 0; i < nU; i++) {
      const iOff = i * VN_UNIT_H;
      for (let d = 0; d < VN_UNIT_H; d++) {
        const gOut = dUOut[iOff + d];
        dUEmb[iOff + d] += gOut;
        const dPre = gOut * siluGrad(oPre[iOff + d]);
        grad[VN_OFF_BO + d] += dPre;
        const rO = VN_OFF_WO + d * VN_UNIT_H;
        for (let j = 0; j < VN_UNIT_H; j++) {
          grad[rO + j] += dPre * saCtx[iOff + j];
          dSaCtx[iOff + j] += dPre * params[rO + j];
        }
      }
    }

    // Backprop Multi-Head Self-Attention
    for (let i = 0; i < nU; i++) {
      const iOff = i * VN_UNIT_H;
      for (let head = 0; head < VN_ATTN_HEADS; head++) {
        const hOff = head * VN_HEAD_DIM;
        const relOff = VN_OFF_REL + head * VN_REL_BUCKETS;
        const wBase = (head * VN_MAX_UNITS + i) * VN_MAX_UNITS;
        let weightedMean = 0;
        const dW = new Float64Array(nU);
        for (let j = 0; j < nU; j++) {
          const w = saW[wBase + j];
          const jOff = j * VN_UNIT_H;
          let dw = 0;
          for (let d = 0; d < VN_HEAD_DIM; d++) {
            const gc = dSaCtx[iOff + hOff + d];
            dw += gc * V[jOff + hOff + d];
            dV[jOff + hOff + d] += w * gc;
          }
          dW[j] = dw;
          weightedMean += w * dw;
        }
        for (let j = 0; j < nU; j++) {
          const dLogit = saW[wBase + j] * (dW[j] - weightedMean);
          grad[relOff + unitPairRelBucket(unitFlat, i, j)] += dLogit;
          const dScaled = dLogit * invSqrtD;
          const jOff = j * VN_UNIT_H;
          for (let d = 0; d < VN_HEAD_DIM; d++) {
            dQ[iOff + hOff + d] += dScaled * K[jOff + hOff + d];
            dK[jOff + hOff + d] += dScaled * Q[iOff + hOff + d];
          }
        }
      }
    }

    // Backprop Q, K, V -> uEmb
    for (let u = 0; u < nU; u++) {
      const eOff = u * VN_UNIT_H;
      for (let d = 0; d < VN_UNIT_H; d++) {
        const gq = dQ[eOff + d];
        const gk = dK[eOff + d];
        const gv = dV[eOff + d];
        const rQ = VN_OFF_WQ + d * VN_UNIT_H;
        const rK = VN_OFF_WK + d * VN_UNIT_H;
        const rV = VN_OFF_WV + d * VN_UNIT_H;
        for (let j = 0; j < VN_UNIT_H; j++) {
          const x = uEmb[eOff + j];
          grad[rQ + j] += gq * x;
          grad[rK + j] += gk * x;
          grad[rV + j] += gv * x;
          dUEmb[eOff + j] += gq * params[rQ + j] + gk * params[rK + j] + gv * params[rV + j];
        }
      }
    }

    // Backprop Unit Encoder
    for (let u = 0; u < nU; u++) {
      const uOff = u * VN_UNIT_IN;
      const eOff = u * VN_UNIT_H;
      for (let h = 0; h < VN_UNIT_H; h++) {
        const dPre = dUEmb[eOff + h] * siluGrad(uPre[eOff + h]);
        grad[VN_OFF_UB1 + h] += dPre;
        const row = VN_OFF_UW1 + h * VN_UNIT_IN;
        for (let k = 0; k < VN_UNIT_IN; k++) {
          grad[row + k] += dPre * unitFlat[uOff + k];
        }
      }
    }
  }

  return { pred: out, sqErr: err * err };
}

/**
 * Exact analytical backpropagation for a single Policy Head listwise cross-entropy sample
 * (with optional label smoothing and Advantage-Weighted Regression weight).
 */
export function backpropPolicySample(
  params: ArrayLike<number>,
  grad: Float64Array,
  candFeatsFlat: ArrayLike<number>,
  numCands: number,
  chosenIdx: number,
  faction: Faction,
  awrWeight = 1.0,
  labelSmooth = 0.05
): number {
  const offW1 = faction === 'RED' ? VN_OFF_RED_PW1 : VN_OFF_BLUE_PW1;
  const offB1 = faction === 'RED' ? VN_OFF_RED_PB1 : VN_OFF_BLUE_PB1;
  const offW2 = faction === 'RED' ? VN_OFF_RED_PW2 : VN_OFF_BLUE_PW2;
  const offB2 = faction === 'RED' ? VN_OFF_RED_PB2 : VN_OFF_BLUE_PB2;

  const logits = new Float64Array(numCands);
  let maxLogit = -Infinity;
  for (let c = 0; c < numCands; c++) {
    const off = c * VN_POLICY_IN;
    let out = params[offB2];
    for (let h = 0; h < VN_POLICY_H; h++) {
      let s = params[offB1 + h];
      const row = offW1 + h * VN_POLICY_IN;
      for (let i = 0; i < VN_POLICY_IN; i++) s += params[row + i] * candFeatsFlat[off + i];
      out += params[offW2 + h] * silu(s);
    }
    logits[c] = out;
    if (out > maxLogit) maxLogit = out;
  }

  let expSum = 0;
  const probs = new Float64Array(numCands);
  for (let c = 0; c < numCands; c++) {
    probs[c] = Math.exp(logits[c] - maxLogit);
    expSum += probs[c];
  }
  for (let c = 0; c < numCands; c++) probs[c] /= expSum;

  const loss = -Math.log(Math.max(1e-9, probs[chosenIdx]));
  const pPre = new Float64Array(VN_POLICY_H);
  const ph = new Float64Array(VN_POLICY_H);

  for (let c = 0; c < numCands; c++) {
    const targetProb = c === chosenIdx ? 1 - labelSmooth : labelSmooth / (numCands - 1);
    const dLogit = (probs[c] - targetProb) * awrWeight;
    const off = c * VN_POLICY_IN;
    grad[offB2] += dLogit;
    for (let h = 0; h < VN_POLICY_H; h++) {
      let s = params[offB1 + h];
      const row = offW1 + h * VN_POLICY_IN;
      for (let i = 0; i < VN_POLICY_IN; i++) s += params[row + i] * candFeatsFlat[off + i];
      pPre[h] = s;
      ph[h] = silu(s);
      grad[offW2 + h] += dLogit * ph[h];
      const dPre = dLogit * params[offW2 + h] * siluGrad(s);
      grad[offB1 + h] += dPre;
      for (let i = 0; i < VN_POLICY_IN; i++) grad[row + i] += dPre * candFeatsFlat[off + i];
    }
  }

  return loss;
}
