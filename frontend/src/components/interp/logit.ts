import type { LogitLensCell } from '../../types/extended';

export type LogitMetric = 'final_top1_prob' | 'entropy';
type Range = readonly [number, number];

export function logitRange(grid: LogitLensCell[][], metric: LogitMetric): Range | null {
  let min = Infinity;
  let max = -Infinity;
  for (const row of grid) {
    for (const cell of row) {
      const value = cell[metric];
      if (Number.isFinite(value)) {
        min = Math.min(min, value);
        max = Math.max(max, value);
      }
    }
  }
  return min <= max ? [min, max] : null;
}

export function logitIntensity(value: number, range: Range | null): number | null {
  if (!range || !Number.isFinite(value)) return null;
  const [min, max] = range;
  if (min === max) return 0.5;
  return Math.max(0, Math.min(1, (value - min) / (max - min)));
}

