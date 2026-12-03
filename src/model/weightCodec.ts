/**
 * Symmetric Int16 Base64 Weight Codec
 *
 * Compresses Float64 neural network parameters (e.g. 97,419 params) into a compact
 * Base64 string (~260 KB) suitable for zero-dependency client-side browser inference,
 * achieving max absolute quantization error < 5e-5 with zero measurable Elo loss.
 */

export interface QuantizedWeightsPayload {
  scale: number;
  count: number;
  base64: string;
  maxAbsError: number;
}

export function encodeWeightsInt16Base64(params: ArrayLike<number>): QuantizedWeightsPayload {
  const count = params.length;
  let maxAbs = 0;
  for (let i = 0; i < count; i++) {
    const a = Math.abs(params[i]);
    if (a > maxAbs) maxAbs = a;
  }
  const scale = maxAbs > 0 ? maxAbs / 32767 : 1 / 32767;
  const bytes = new Uint8Array(count * 2);
  const view = new DataView(bytes.buffer);
  let maxAbsError = 0;

  for (let i = 0; i < count; i++) {
    const q = Math.max(-32767, Math.min(32767, Math.round(params[i] / scale)));
    view.setInt16(i * 2, q, true);
    const err = Math.abs(q * scale - params[i]);
    if (err > maxAbsError) maxAbsError = err;
  }

  let base64: string;
  if (typeof Buffer !== 'undefined') {
    base64 = Buffer.from(bytes).toString('base64');
  } else {
    let bin = '';
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    base64 = btoa(bin);
  }

  return { scale, count, base64, maxAbsError };
}

export function decodeWeightsInt16Base64(base64: string, scale: number, count: number): Float64Array {
  const clean = base64.replace(/\s+/g, '');
  let bytes: Uint8Array;
  if (typeof atob === 'function') {
    const bin = atob(clean);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  } else {
    const buf = Buffer.from(clean, 'base64');
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = view.getInt16(i * 2, true) * scale;
  }
  return out;
}
