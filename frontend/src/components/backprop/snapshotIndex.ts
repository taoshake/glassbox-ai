export function normalizeSnapshotSteps(raw: readonly number[]): number[] {
  const valid = raw.filter(step => Number.isSafeInteger(step) && step >= 0);
  return [...new Set(valid)].sort((a, b) => a - b);
}

/** Resolve a saved step on the ordered timeline. A null selection follows the newest snapshot. */
export function snapshotIndex(steps: readonly number[], selectedStep: number | null): number {
  if (!steps.length || selectedStep === null) return steps.length - 1;
  const after = steps.findIndex(step => step > selectedStep);
  return after < 0 ? steps.length - 1 : Math.max(0, after - 1);
}
