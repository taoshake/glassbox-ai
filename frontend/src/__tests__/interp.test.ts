import { describe, expect, it } from 'vitest';
import { contributionLabel, headContributions, normalizeEffectMatrix, sortContributions, sumContributions } from '../components/interp/causal';
import { logitIntensity, logitRange } from '../components/interp/logit';
import { formatPrecisionError, probabilityShift } from '../components/interp/precision';
import type { DLAComponent, LogitLensCell } from '../types/extended';

describe('Logit Lens 色阶', () => {
  const cell = (entropy: number, probability: number): LogitLensCell =>
    ({ top_tokens: [], entropy, final_top1_prob: probability });
  const grid = [[cell(3, 0.25), cell(1, 0.5)], [cell(2, 0.125), cell(4, 0.375)]];

  it('按当前指标取整个阶段 × 位置矩阵的值域', () => {
    expect(logitRange(grid, 'entropy')).toEqual([1, 4]);
    expect(logitRange(grid, 'final_top1_prob')).toEqual([0.125, 0.5]);
    expect(logitIntensity(2, logitRange(grid, 'entropy'))).toBeCloseTo(1 / 3);
  });
  it('色阶边界可饱和，常量矩阵使用同一中间色', () => {
    expect(logitIntensity(-1, [0, 1])).toBe(0);
    expect(logitIntensity(2, [0, 1])).toBe(1);
    expect(logitIntensity(0, [0, 0])).toBe(0.5);
  });
  it('没有有限观测时保留无色状态', () => {
    expect(logitRange([], 'final_top1_prob')).toBeNull();
    expect(logitRange([[cell(NaN, 0), cell(-Infinity, 1)]], 'entropy')).toBeNull();
    expect(logitIntensity(NaN, [0, 1])).toBeNull();
    expect(logitIntensity(0, null)).toBeNull();
  });
});

describe('直接 Logit 归因', () => {
  const components: DLAComponent[] = [
    { name: 'mlp', layer_idx: 0, head_idx: null, contribution: 0.25 },
    { name: 'attention_head', layer_idx: 1, head_idx: 1, contribution: 1.5 },
    { name: 'attention_head', layer_idx: 0, head_idx: 1, contribution: -2 },
    { name: 'embedding', layer_idx: null, head_idx: null, contribution: 1.5 },
    { name: 'attention_head', layer_idx: 0, head_idx: 0, contribution: 0 },
  ];
  it('按执行次序显示嵌入、层内各头及 MLP', () => {
    expect(sortContributions(components, 'layer').map(contributionLabel)).toEqual([
      '词嵌入', '第 1 层 · 注意力头 0', '第 1 层 · 注意力头 1', '第 1 层 · 前馈网络', '第 2 层 · 注意力头 1',
    ]);
  });
  it('按绝对值降序排列有符号贡献，且不改写原始响应', () => {
    const sorted = sortContributions(components, 'magnitude');
    expect(sorted.map(c => c.contribution)).toEqual([-2, 1.5, 1.5, 0.25, 0]);
    expect(sorted.slice(1, 3).map(contributionLabel)).toEqual(['词嵌入', '第 2 层 · 注意力头 1']);
    expect(components[0].name).toBe('mlp');
  });
  it('按符号逐项复算贡献之和，矩阵只计入注意力头', () => {
    expect(sumContributions(components)).toBe(1.25);
    expect(normalizeEffectMatrix(headContributions(components))).toEqual([[0, -2], [null, 1.5]]);
  });
});

describe('激活修补矩阵', () => {
  it('按词元列补齐缺失读数，同时保留真实的零值和负值', () => {
    const rows = [[-0.125, 0], [], [0.5, NaN, Infinity]];
    expect(normalizeEffectMatrix(rows, 4)).toEqual([
      [-0.125, 0, null, null], [null, null, null, null], [0.5, null, null, null],
    ]);
    expect(rows[0]).toEqual([-0.125, 0]);
  });
  it('保留比表头更宽的实测行，空矩阵没有补造的层', () => {
    expect(normalizeEffectMatrix([[0], [1, 2]], 1)).toEqual([[0, null], [1, 2]]);
    expect(normalizeEffectMatrix([], 5)).toEqual([]);
  });
});

describe('精度误差与候选词概率偏移', () => {
  it('微小的非零误差仍以科学计数法可见', () => {
    expect(formatPrecisionError(0)).toBe('0.000000');
    expect(formatPrecisionError(1e-9)).toBe('1.000000e-9');
    expect(formatPrecisionError(-3.125)).toBe('-3.125000');
  });
  it('区分缺失值和三种带标记的 SNR 特殊值', () => {
    expect(formatPrecisionError(null)).toBe('—');
    expect(formatPrecisionError(null, '+inf')).toBe('+∞');
    expect(formatPrecisionError(null, '-inf')).toBe('−∞');
    expect(formatPrecisionError(null, 'nan')).toBe('NaN');
  });
  it('按词元 ID 比较同词概率，保留基线 Top-10 以外的未知偏移', () => {
    const candidate = (id: number, prob: number) => ({ id, display: '同形', prob, logit: 0 });
    const baseline = [candidate(42, 0.375), candidate(0, 0.25)];
    expect(probabilityShift(candidate(0, 0.375), baseline)).toBe(0.125);
    expect(probabilityShift(candidate(42, 0.25), baseline)).toBe(-0.125);
    expect(probabilityShift(candidate(3, 0.25), baseline)).toBeNull();
  });
});
