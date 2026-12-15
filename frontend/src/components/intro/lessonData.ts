import type { Observation } from '../common/seasonExperiment';

export function percent(value: number) {
  return value.toLocaleString('zh-CN', {style:'percent', maximumSignificantDigits:4});
}

export function rowOf(values: Float32Array, width: number, index: number) {
  return values.subarray(index * width, (index + 1) * width);
}

/** Locate repeated tokens in the real prefix, including punctuation. */
export function repeatedTokens({tokens}: Observation) {
  for (let end=tokens.length-1; end>0; end--) {
    const first = tokens.findIndex(t=>t.id===tokens[end].id);
    if (first!==end) return [first,end] as const;
  }
  return null;
}

export function probabilityRank(values: Float32Array, target: number) {
  let rank = 1;
  for (const value of values) if (value > values[target]) rank++;
  return rank;
}

export function largestChange(before: Float32Array, after: Float32Array) {
  let index = 0;
  for (let i=1; i<before.length; i++) {
    if (Math.abs(before[i]-after[i]) > Math.abs(before[index]-after[index])) index=i;
  }
  return index;
}
