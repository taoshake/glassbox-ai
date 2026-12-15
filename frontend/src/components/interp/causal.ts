import type { EChartsOption } from 'echarts';
import type { DLAComponent } from '../../types/extended';

export type ContributionOrder = 'layer' | 'magnitude';
export type EffectRows = ReadonlyArray<ReadonlyArray<number | null>>;

export function sortContributions(components: readonly DLAComponent[], order: ContributionOrder) {
  return [...components].sort((a, b) => {
    if (order === 'magnitude') {
      const difference = Math.abs(b.contribution) - Math.abs(a.contribution);
      if (difference !== 0) return difference;
    }
    // The embedding precedes layer 0. Within each layer the MLP follows the heads.
    return (a.layer_idx ?? -1) - (b.layer_idx ?? -1)
      || (a.head_idx ?? Number.MAX_SAFE_INTEGER) - (b.head_idx ?? Number.MAX_SAFE_INTEGER);
  });
}

export function sumContributions(components: readonly DLAComponent[]) {
  return components.reduce((total, component) => total + component.contribution, 0);
}

export function contributionLabel(component: DLAComponent) {
  if (component.layer_idx === null) return component.name === 'embedding' ? '词嵌入' : component.name;
  return component.head_idx === null
    ? `第 ${component.layer_idx + 1} 层 · ${component.name === 'mlp' ? '前馈网络' : component.name}`
    : `第 ${component.layer_idx + 1} 层 · 注意力头 ${component.head_idx+1}`;
}

export function headContributions(components: readonly DLAComponent[]) {
  const rows: (number | null)[][] = [];
  for (const { layer_idx, head_idx, contribution } of components) {
    if (layer_idx === null) continue;
    while (rows.length <= layer_idx) rows.push([]);
    if (head_idx !== null) rows[layer_idx][head_idx] = contribution;
  }
  return rows;
}

export function normalizeEffectMatrix(rows: EffectRows, minColumns = 0): (number | null)[][] {
  const width = rows.reduce((maxWidth, row) => Math.max(maxWidth, row.length), minColumns);
  return rows.map(row => Array.from({ length: width }, (_, column) => {
    const value = row[column];
    return Number.isFinite(value) ? value : null;
  }));
}

export function signedBars(entries: { label: string; value: number }[], name: string): EChartsOption {
  const scrollable = entries.length > 16;
  return {
    grid: { top: 10, left: 8, bottom: 12, right: scrollable ? 46 : 16, containLabel: true },
    tooltip: { trigger: 'axis', renderMode: 'richText', confine: true, axisPointer: { type: 'shadow' } },
    xAxis: { type: 'value', splitLine: { lineStyle: { color: '#dddbe7' } } },
    yAxis: { type: 'category', inverse: true, data: entries.map(entry => entry.label), axisLabel: { interval: 0 } },
    dataZoom: scrollable
      ? [{ type: 'slider', yAxisIndex: 0, right: 3, width: 15, startValue: 0, endValue: 15, showDetail: false }]
      : [],
    series: [{
      type: 'bar', name, barMaxWidth: 15,
      data: entries.map(({ value }) => ({
        value, itemStyle: { color: value < 0 ? '#b76c4b' : '#7160be' },
      })),
    }],
  };
}
