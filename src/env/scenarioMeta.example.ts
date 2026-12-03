import type { ScenarioMeta } from './wargameEnv';

/**
 * Fictional placeholder scenario metadata demonstrating how an external
 * hex-and-counter wargame engine supplies its own coordinates and unit counts
 * without hardcoding any copyrighted board game data into the AI core.
 */
export const EXAMPLE_SCENARIO_META: ScenarioMeta = {
  mapCols: 16,
  mapRows: 18,
  maxTurn: 7,
  keyCityHexIds: ['CITY_ALPHA', 'CITY_BETA', 'CITY_GAMMA'],
  primaryObjectiveHexId: 'CITY_ALPHA',
  initialGarrisonIds: ['BLUE_GARRISON_1', 'BLUE_GARRISON_2'],
  totalRedUnits: 14,
  totalBlueUnits: 20,
};
