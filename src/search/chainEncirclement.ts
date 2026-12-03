/**
 * Graph-Theoretic BFS 1-Hex Ring Chain Rotation for Physical Encirclement
 *
 * Given a target hex surrounded by ring hexes `ringHexes` (typically 6 hexes),
 * when some ring hexes are empty while other ring hexes contain stacked (>= 2)
 * friendly units, finds shortest chain shifts:
 *     empty_h0 <- h1 <- h2 <- ... <- source_hk (where source_hk retains >= 1 unit)
 * so all empty ring slots are sealed without leaving behind an unguarded gap.
 *
 * Notice the intermediate-chain invariance: `canLeaveSoloSafe` is checked ONLY
 * at the chain tail `source_hk` (which will not receive a replacement mover), NOT
 * at intermediate nodes where the next link immediately steps in to cover.
 */

export interface RingUnit {
  id: string;
  hexId: string;
  combatStrength: number;
  isSupportUnit?: boolean;
  canMove: boolean;
}

export interface ChainStep {
  unitId: string;
  fromHex: string;
  toHex: string;
}

export function planRingChainRotation(
  ringHexes: readonly string[],
  friendlyUnitsOnRing: readonly RingUnit[],
  enemyOccupiedRingHexes: ReadonlySet<string>,
  reachByUnit: ReadonlyMap<string, ReadonlySet<string>>,
  canLeaveSoloSafe: (hexId: string, remainingUnit: RingUnit) => boolean = () => true
): ChainStep[] {
  // Clone mutable ring occupancy state for multi-pass planning
  const hexToUnits = new Map<string, RingUnit[]>();
  for (const h of ringHexes) hexToUnits.set(h, []);
  for (const u of friendlyUnitsOnRing) {
    const arr = hexToUnits.get(u.hexId);
    if (arr) arr.push(u);
  }

  const rotatedIds = new Set<string>();
  const allSteps: ChainStep[] = [];

  for (let pass = 0; pass < ringHexes.length; pass++) {
    const emptyHexes = ringHexes.filter(
      (h) => !enemyOccupiedRingHexes.has(h) && (hexToUnits.get(h)?.length ?? 0) === 0
    );
    if (emptyHexes.length === 0) break;

    let foundChain: { mover: RingUnit; from: string; to: string }[] | null = null;

    for (const emptyNb of emptyHexes) {
      const parent = new Map<string, { prevHex: string; mover: RingUnit }>();
      const visited = new Set<string>([emptyNb]);
      const queue: string[] = [emptyNb];
      let sourceHex: string | null = null;

      while (queue.length > 0 && !sourceHex) {
        const targetHex = queue.shift()!;
        for (const nb of ringHexes) {
          if (visited.has(nb)) continue;
          const hereUnits = hexToUnits.get(nb) ?? [];
          if (hereUnits.length === 0) continue;

          const movers = hereUnits
            .filter((u) => {
              if (!u.canMove || rotatedIds.has(u.id)) return false;
              const rSet = reachByUnit.get(u.id);
              return Boolean(rSet && rSet.has(targetHex));
            })
            .sort((a, b) => {
              const aSup = a.isSupportUnit ? 1 : 0;
              const bSup = b.isSupportUnit ? 1 : 0;
              if (aSup !== bSup) return aSup - bSup;
              return b.combatStrength - a.combatStrength;
            });

          if (movers.length === 0) continue;
          const chosenMover = movers[0];
          visited.add(nb);
          parent.set(nb, { prevHex: targetHex, mover: chosenMover });

          // Only enforce solo-guard safety when terminating at the chain source
          const canStopHere =
            hereUnits.length >= 2 &&
            (hereUnits.length >= 3 ||
              canLeaveSoloSafe(nb, hereUnits[0].id === chosenMover.id ? hereUnits[1] : hereUnits[0]));

          if (canStopHere) {
            sourceHex = nb;
            break;
          }
          queue.push(nb);
        }
      }

      if (sourceHex) {
        const chain: { mover: RingUnit; from: string; to: string }[] = [];
        let cur = sourceHex;
        while (cur !== emptyNb) {
          const edge = parent.get(cur)!;
          chain.push({ mover: edge.mover, from: cur, to: edge.prevHex });
          cur = edge.prevHex;
        }
        chain.reverse(); // execute head-first so emptyNb is filled before preceding hexes vacate
        foundChain = chain;
        break;
      }
    }

    if (!foundChain) break;

    for (const step of foundChain) {
      rotatedIds.add(step.mover.id);
      const fromArr = hexToUnits.get(step.from)!;
      const idx = fromArr.findIndex((x) => x.id === step.mover.id);
      if (idx !== -1) fromArr.splice(idx, 1);
      hexToUnits.get(step.to)!.push(step.mover);
      allSteps.push({ unitId: step.mover.id, fromHex: step.from, toHex: step.to });
    }
  }

  return allSteps;
}
