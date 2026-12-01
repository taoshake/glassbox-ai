import type { JsonNumber, ProvenanceResult, Special } from '../../types/api';
import { exactScalar, formatScalar } from '../common/ScalarFormat';

export function scalarText(value: JsonNumber | null | undefined, special?: Special | null): string {
  if (special) return formatScalar({ value: null, special });
  if (value == null) return '—';
  if (typeof value === 'number') return exactScalar(value);
  return scalarText(value.value, value.special);
}

/** Named scalar fields carry sibling special flags; vector entries carry their own flags. */
export function fieldText<T extends object>(record: T, key: keyof T & string): string {
  const special: unknown = Reflect.get(record, key + '_special') ??
    (key === 'output_value' ? Reflect.get(record, 'special') : undefined);
  const tag = special === '-inf' || special === '+inf' || special === 'nan' ? special : null;
  return scalarText(record[key] as JsonNumber | null, tag);
}

export function chartNumber(value: JsonNumber | null | undefined): number | null {
  const n = typeof value === 'number' ? value : value?.special ? null : value?.value;
  return n != null && Number.isFinite(n) ? n : null;
}

export function formatProvenance(result: ProvenanceResult) {
  let title: string;
  let location: string;
  switch (result.kind) {
    case 'matmul':
      title = '矩阵点积 (MatMul)';
      location = `收缩维度 K = ${result.k_len}`;
      break;
    case 'rmsnorm':
      title = '均方根归一化 (RMSNorm)';
      location = `词元 ${result.token_idx} · 维度 ${result.dim_idx}`;
      break;
    case 'rope':
      title = '旋转位置编码 (RoPE)';
      location = `注意力头 ${result.head_idx} · 词元 ${result.token_idx} · 维度对 ${result.pair_idx}（${result.dim_a}, ${result.dim_b}）`;
      break;
    case 'softmax':
      title = '归一化指数 (Softmax)';
      location = `行 [${result.row_coord.join(', ')}] · 列 ${result.col_idx}`;
      break;
    case 'elementwise':
      title = '逐元素运算 (Elementwise)';
      location = `操作数坐标 [${result.coord.join(', ')}]`;
      break;
    case 'lookup':
      title = '词嵌入查表 (Lookup)';
      location = `权重行 ${result.weight_row_index} · 维度 ${result.dim_idx}`;
      break;
    case 'moe_route':
      title = '混合专家路由 (MoE)';
      location = `词元 ${result.token_idx} · 维度 ${result.dim_idx} · 入选专家 [${result.selected_experts.join(', ')}]`;
      break;
  }
  return {
    title, location,
    formula: result.formula_substituted,
    output: fieldText(result, 'output_value'),
    reconstructed: fieldText(result, 'reconstructed_sum'),
    error: result.numerical_error === null && !result.numerical_error_special
      ? '不适用' : fieldText(result, 'numerical_error'),
  };
}
