export const ROUT_LINE_DEPTH = 8;

export function routLineZ(spawnZ: number): number {
  return spawnZ - ROUT_LINE_DEPTH;
}

export function hasRoutedOffField(unitZ: number, spawnZ: number): boolean {
  return unitZ < routLineZ(spawnZ);
}

export function isPastRearEdge(unitZ: number, spawnZ: number): boolean {
  return unitZ < spawnZ - ROUT_LINE_DEPTH - 4;
}

export function hasRoutedOffField(unitZ: number, spawnZ: number): boolean {
  return unitZ <= routLineZ(spawnZ);
}
