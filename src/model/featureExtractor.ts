import type { AbstractUnit, Faction, WargameEnv } from '../env/wargameEnv';
import { VN_MAX_UNITS, VN_POLICY_IN, VN_UNIT_IN } from './graphValuePolicyNet';

/**
 * Abstract Unit-Graph & Candidate Policy Feature Extractor
 *
 * Implements the exact 20-dim unit node feature vector and 32-dim candidate move
 * policy feature vector defined in docs/FEATURE_SPEC.md, purely via WargameEnv<TState>.
 */

export function fillUnitGraphFeatures<TState>(
  outUnitFlat: Float64Array,
  env: WargameEnv<TState>,
  state: TState
): number {
  const meta = env.getScenarioMeta();
  const keyCitySet = new Set(meta.keyCityHexIds);
  const allUnits = env.getUnits(state);
  const active: AbstractUnit[] = [];

  for (let i = 0; i < allUnits.length; i++) {
    const u = allUnits[i];
    if (!u.eliminated && !u.onReinforceTrack && u.hexId) {
      active.push(u);
      if (active.length >= VN_MAX_UNITS) break;
    }
  }
  const n = active.length;
  if (n === 0) return 0;

  const strs = new Float64Array(n);
  const facs = new Int8Array(n); // +1 RED, -1 BLUE
  const vps = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    strs[i] = active[i].combatStrength;
    facs[i] = active[i].faction === 'RED' ? 1 : -1;
    vps[i] = active[i].vpOnElimination;
  }

  const midCol = (meta.mapCols + 1) / 2;
  const halfCol = Math.max(1, meta.mapCols / 2);
  const midRow = (meta.mapRows + 1) / 2;
  const halfRow = Math.max(1, meta.mapRows / 2);

  for (let i = 0; i < n; i++) {
    const u = active[i];
    const hex = u.hexId!;
    const myFac = facs[i];
    const myFaction: Faction = myFac === 1 ? 'RED' : 'BLUE';
    const off = i * VN_UNIT_IN;

    let r1Friend = 0;
    let r1Enemy = 0;
    let r2Friend = 0;
    let r2Enemy = 0;
    let minEnemyVpDist = 8;
    let minFriendVpDist = 8;

    for (let j = 0; j < n; j++) {
      if (j === i) continue;
      const d = env.hexDistance(hex, active[j].hexId!);
      const s = strs[j];
      if (facs[j] === myFac) {
        if (d <= 1) r1Friend += s;
        else if (d === 2) r2Friend += s;
        if (vps[j] !== 0 && d < minFriendVpDist) minFriendVpDist = d;
      } else {
        if (d === 1) r1Enemy += s;
        else if (d === 2) r2Enemy += s;
        if (vps[j] !== 0 && d < minEnemyVpDist) minEnemyVpDist = d;
      }
    }

    const nbs = env.getNeighbors(hex);
    let enemyOccNb = 0;
    let openSafeNb = 0;
    for (let k = 0; k < nbs.length; k++) {
      const nb = nbs[k];
      let hasEnemy = false;
      for (let j = 0; j < n; j++) {
        if (facs[j] !== myFac && active[j].hexId === nb) {
          hasEnemy = true;
          break;
        }
      }
      if (hasEnemy) enemyOccNb++;
      else if (!env.isInEnemyZoc(state, nb, myFaction)) openSafeNb++;
    }

    const { col, row } = env.parseHexCoord(hex);
    const nbLen = Math.max(1, nbs.length);

    outUnitFlat[off + 0] = myFac;
    outUnitFlat[off + 1] = Math.min(1.5, strs[i] / 10);
    outUnitFlat[off + 2] = Math.max(-1, Math.min(1, vps[i] / 3));
    outUnitFlat[off + 3] = u.damaged ? 1 : 0;
    outUnitFlat[off + 4] = u.disordered ? 1 : 0;
    outUnitFlat[off + 5] = env.isUrbanHex(hex) ? 1 : 0;
    outUnitFlat[off + 6] = keyCitySet.has(hex) ? 1 : 0;
    outUnitFlat[off + 7] = u.hasDefensiveOrder ? 1 : 0;
    outUnitFlat[off + 8] = Math.min(1.5, r1Friend / 18);
    outUnitFlat[off + 9] = Math.min(1.5, r1Enemy / 18);
    outUnitFlat[off + 10] = enemyOccNb / nbLen;
    outUnitFlat[off + 11] = openSafeNb / nbLen;
    outUnitFlat[off + 12] = nbs.length / 6;
    outUnitFlat[off + 13] = Math.min(1.5, r2Friend / 24);
    outUnitFlat[off + 14] = Math.min(1.5, r2Enemy / 24);
    outUnitFlat[off + 15] = Math.max(0, 1 - (r1Friend + r2Friend) / 12);
    outUnitFlat[off + 16] = (col - midCol) / halfCol;
    outUnitFlat[off + 17] = (row - midRow) / halfRow;
    outUnitFlat[off + 18] = minEnemyVpDist / 8;
    outUnitFlat[off + 19] = minFriendVpDist / 8;
  }

  return n;
}

/**
 * Extracts the 32-dim candidate move feature vector for the faction Policy Head.
 */
export function fillMovePolicyFeatures<TState>(
  out: Float64Array,
  env: WargameEnv<TState>,
  state: TState,
  u: AbstractUnit,
  candHex: string,
  phaseMoveTag: -1 | 0 | 1 = 0
): void {
  out.fill(0, 0, VN_POLICY_IN);
  const meta = env.getScenarioMeta();
  const keyCitySet = new Set(meta.keyCityHexIds);
  const oldHex = u.hexId!;
  const faction = u.faction;
  const enemy: Faction = faction === 'RED' ? 'BLUE' : 'RED';
  const myStr = u.combatStrength;
  const allUnits = env.getUnits(state);
  const turn = env.getTurn(state);
  const primaryCity = meta.primaryObjectiveHexId ?? meta.keyCityHexIds[0] ?? candHex;

  let adjEnemyStr = 0;
  let nearEnemyStr = 0;
  let adjWeakEnemy = 0;
  let minEnemyDist = 99;
  let sameHexFriendStr = 0;
  let sameHexHighVp = 0;
  let localFriendStr = myStr;
  let adjVpEnemy = 0;
  let redAlive = 0;
  let blueAlive = 0;
  let nearestReliefDist = 99;

  for (let i = 0; i < allUnits.length; i++) {
    const o = allUnits[i];
    if (o.eliminated || !o.hexId) continue;
    if (o.faction === 'RED') redAlive++;
    else blueAlive++;
    if (o.id === u.id) continue;

    const d = env.hexDistance(candHex, o.hexId);
    const s = o.combatStrength;
    if (o.faction === enemy) {
      if (d < minEnemyDist) minEnemyDist = d;
      if (d === 1) {
        adjEnemyStr += s;
        if (o.damaged || o.disordered) adjWeakEnemy++;
        if (o.vpOnElimination !== 0 || o.hexId === primaryCity) adjVpEnemy++;
      }
      if (d <= 2) nearEnemyStr += s;
      if (o.hexId !== primaryCity && s >= 4 && d < nearestReliefDist) nearestReliefDist = d;
    } else {
      if (d <= 1) localFriendStr += s;
      if (d === 0) {
        sameHexFriendStr += s;
        if (Math.abs(o.vpOnElimination) >= 2) sameHexHighVp++;
      }
    }
  }

  const garrisonSet = new Set(meta.initialGarrisonIds ?? []);
  const primaryWindowActive =
    turn <= 2 &&
    allUnits.some(
      (o) => !o.eliminated && o.hexId === primaryCity && (garrisonSet.size === 0 ? o.faction === 'BLUE' : garrisonSet.has(o.id))
    );

  // Determine nearest dynamic tactical target hex
  let targetHex = primaryCity;
  if (!primaryWindowActive || (faction === 'RED' && env.hexDistance(oldHex, primaryCity) >= 5)) {
    let bestD = 99;
    for (let i = 0; i < allUnits.length; i++) {
      const o = allUnits[i];
      if (!o.eliminated && o.hexId && o.faction === enemy && o.vpOnElimination !== 0) {
        const d = env.hexDistance(oldHex, o.hexId);
        if (d < bestD) {
          bestD = d;
          targetHex = o.hexId;
        }
      }
    }
  }

  const nbs = env.getNeighbors(candHex);
  const inZoc = env.isInEnemyZoc(state, candHex, faction);
  const redCities = env.getRedControlledCities(state);
  const redCitySet = new Set(redCities);
  const redVpCities = meta.keyCityHexIds.filter((c) => redCitySet.has(c)).length;
  const isEmptyBlueVpCity =
    keyCitySet.has(candHex) && !redCitySet.has(candHex) && env.getUnitsAtHex(state, candHex, 'BLUE').length === 0;
  const liveScore = env.computeLiveScore(state);

  // 0..15: Local tactical geometry & combat posture
  out[0] = (env.hexDistance(oldHex, targetHex) - env.hexDistance(candHex, targetHex)) / 5;
  out[1] = Math.min(1, adjEnemyStr / 12);
  out[2] = Math.min(1, nearEnemyStr / 20);
  out[3] = Math.min(1, localFriendStr / 15);
  out[4] = Math.min(1, (myStr + sameHexFriendStr) / 10);
  out[5] = Math.min(1, adjWeakEnemy / 2);
  out[6] = Math.min(1, adjVpEnemy / 2);
  out[7] = Math.min(5, minEnemyDist) / 5;
  out[8] = inZoc ? 1 : 0;
  out[9] = env.isUrbanHex(candHex) ? 1 : 0;
  out[10] = keyCitySet.has(candHex) ? 1 : 0;
  out[11] = nbs.length / 6;
  out[12] = sameHexHighVp > 0 ? 1 : 0;
  out[13] = u.damaged || u.disordered ? 1 : 0;
  out[14] = u.isSupportUnit ? 1 : Math.abs(u.vpOnElimination) >= 2 ? 0.5 : 0;
  out[15] = phaseMoveTag;

  // 16..23: Global strategic context
  out[16] = (turn - 1) / Math.max(1, meta.maxTurn - 1);
  out[17] = Math.tanh(liveScore / 4.0);
  out[18] = primaryWindowActive ? 1 : 0;
  out[19] = meta.keyCityHexIds.length > 0 ? redVpCities / meta.keyCityHexIds.length : 0;
  out[20] = redAlive / Math.max(1, meta.totalRedUnits);
  out[21] = blueAlive / Math.max(1, meta.totalBlueUnits);
  out[22] = Math.min(1, env.hexDistance(candHex, primaryCity) / 12);
  out[23] = isEmptyBlueVpCity ? 1 : 0;

  // 24..31: Normalized spatial coordinates + physical/ZOC encirclement & screening geometry
  const midCol = (meta.mapCols + 1) / 2;
  const midRow = (meta.mapRows + 1) / 2;
  const fromPos = env.parseHexCoord(oldHex);
  const toPos = env.parseHexCoord(candHex);
  out[24] = (fromPos.col - midCol) / Math.max(1, midCol);
  out[25] = (fromPos.row - midRow) / Math.max(1, midRow);
  out[26] = (toPos.col - midCol) / Math.max(1, midCol);
  out[27] = (toPos.row - midRow) / Math.max(1, midRow);

  // Encirclement closure signal around adjacent enemy hexes
  let fillsEmptyRing = 0;
  let completesPhysSurr = 0;
  let completesZocSurr = 0;
  if (adjEnemyStr > 0) {
    for (let ni = 0; ni < nbs.length; ni++) {
      const eHex = nbs[ni];
      if (env.getUnitsAtHex(state, eHex, enemy).length === 0) continue;
      const eNbs = env.getNeighbors(eHex);
      let occBefore = 0;
      let zocCovBefore = 0;
      const candWasEmpty = env.getUnitsAtHex(state, candHex, faction).every((f) => f.id === u.id);
      for (let k = 0; k < eNbs.length; k++) {
        const enb = eNbs[k];
        if (env.getUnitsAtHex(state, enb, faction).some((f) => f.id !== u.id)) occBefore++;
        if (env.getUnitsAtHex(state, enb, faction).some((f) => f.id !== u.id) || env.isInEnemyZoc(state, enb, enemy)) {
          zocCovBefore++;
        }
      }
      if (candWasEmpty) fillsEmptyRing = 1;
      if (candWasEmpty && occBefore + 1 >= eNbs.length) completesPhysSurr = 1;
      if (zocCovBefore + 1 >= eNbs.length) completesZocSurr = 1;
    }
  }

  out[28] = fillsEmptyRing;
  out[29] = completesPhysSurr;
  out[30] = completesZocSurr;
  out[31] = Math.max(0, 1 - nearestReliefDist / 8);
}
