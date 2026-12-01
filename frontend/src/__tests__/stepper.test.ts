import { describe, expect, it } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { filterTape, tapeNeighbor } from '../workbenches/StepperWorkbench';
import { chartNumber, fieldText, formatProvenance, scalarText } from '../components/micro/provenanceFormat';
import { ProvenancePanel } from '../components/micro/ProvenancePanel';
import type { CellResult, OpRecord, ProvenanceResult } from '../types/api';

function operation(index: number, type: string, category: string, layer: number | null, block: string, name: string): OpRecord {
  return {
    op_index: index, op_id: 'op_' + String(index).padStart(3, '0'), op_type: type, category,
    layer_idx: layer, block, parent_group: layer === null ? block : `layer_${layer}.${block}`,
    display_name: name, source_ref: { file: 'model_minimind.py', start_line: 1, end_line: 2 },
    inputs: [], params: [], outputs: [], attributes: {}, formula_latex: '', zh_explain: '',
    supports_provenance: true, duration_ms: 1,
    delta: {
      comparable: false, input_tensor_id: null, output_tensor_id: null, delta_tensor_id: null,
      l2_diff: null, mean_abs_diff: null, max_abs_diff: null, cosine_similarity: null, norm_ratio: null, top_changed: null,
    },
  };
}
const ops = [
  operation(0, 'embed_lookup', 'lookup', null, 'embedding', '词嵌入查表'),
  operation(1, 'attn.q_norm', 'rmsnorm', 0, 'self_attn', '查询头归一化'),
  operation(2, 'attn.rope_q', 'rope', 0, 'self_attn', '查询旋转'),
  operation(3, 'attn.qk_matmul', 'matmul', 0, 'self_attn', '注意力打分'),
  operation(4, 'residual.add_attn', 'elementwise', 0, 'residual_1', '注意力残差相加'),
  operation(5, 'ffn.up_proj', 'matmul', 0, 'mlp', '上投影'),
  operation(6, 'moe.router_logits', 'matmul', 1, 'mlp_moe', '专家路由打分'),
  operation(7, 'moe.expert.silu', 'elementwise', 1, 'mlp_moe', '专家门控激活'),
  operation(8, 'sampling.final_probs', 'softmax', null, 'sampling', '最终采样概率'),
];

describe('执行磁带', () => {
  it.each([
    ['All', [0, 1, 2, 3, 4, 5, 6, 7, 8]], ['MatMul', [3, 5, 6]], ['RMSNorm', [1]], ['RoPE', [2]],
    ['Attention', [1, 2, 3]], ['FFN', [5, 7]], ['MoE', [6, 7]], ['Residual', [4]], ['Sampling', [8]],
  ] as const)('按 %s 筛选，保留原始执行顺序', (category, expected) => {
    expect(filterTape(ops, category, '').map(op => op.op_index)).toEqual(expected);
  });
  it('同时搜索编号、组名和中文算子名称', () => {
    expect(filterTape(ops, 'MoE', ' LAYER_1  打分 ')).toEqual([ops[6]]);
    expect(filterTape(ops, 'All', 'OP_008')).toEqual([ops[8]]);
    expect(filterTape(ops, 'Attention', 'op_008')).toEqual([]);
  });
  it('播放与单步跳过隐藏项，在两端停止', () => {
    const tape = filterTape(ops, 'MatMul', '');
    expect(tapeNeighbor(tape, ops[3], 1)).toEqual(ops[5]);
    expect(tapeNeighbor(tape, ops[5], -1)).toEqual(ops[3]);
    expect(tapeNeighbor(tape, ops[4], -1)).toEqual(ops[3]);
    expect(tapeNeighbor(tape, ops[6], 1)).toBeUndefined();
    expect(tapeNeighbor(tape, ops[3], -1)).toBeUndefined();
    expect(tapeNeighbor([], ops[0], 1)).toBeUndefined();
  });
  it('跨层跳转到相邻层内的第一个可见算子', () => {
    expect(tapeNeighbor(ops, ops[0], 1, true)).toEqual(ops[1]);
    expect(tapeNeighbor(ops, ops[3], 1, true)).toEqual(ops[6]);
    expect(tapeNeighbor(ops, ops[7], -1, true)).toEqual(ops[1]);
    expect(tapeNeighbor(ops, ops[8], -1, true)).toEqual(ops[6]);
    expect(tapeNeighbor(ops, ops[7], 1, true)).toBeUndefined();
    expect(tapeNeighbor(filterTape(ops, 'MatMul', ''), ops[7], -1, true)).toEqual(ops[3]);
  });
});

const base: CellResult = {
  output_coord: [0, 1], output_slot: 'out', output_value: 4, reconstructed_sum: 4,
  special: null, numerical_error: 0, formula_substituted: '2 × 2',
};
const cases: { result: ProvenanceResult; title: string; location: string }[] = [
  { result: {
    ...base, kind: 'matmul', k_len: 2, a_label: '输入', b_label: '权重', a_values: [2, 1], b_values: [3, -2],
    products: [6, -2], cumsum: [6, 4], top_positive: [{k: 0, a: 2, b: 3, product: 6}],
    top_negative: [{k: 1, a: 1, b: -2, product: -2}], formula_substituted: '(2 × 3) + (1 × -2)',
  }, title: 'MatMul', location: 'K = 2' },
  { result: {
    ...base, kind: 'rmsnorm', output_coord: [2, 1], formula_substituted: '1 × 4',
    token_idx: 2, dim_idx: 1, x_val: 2, x_sq: 4, mean_sq: 4, eps: 0,
    rms: 2, rsqrt: 0.5, x_norm: 1, gamma: 4, y_val: 4, all_x_sq_top_contributors: [{dim_idx: 1, x_sq: 4}],
  }, title: 'RMSNorm', location: '词元 2 · 维度 1' },
  { result: {
    ...base, kind: 'rope', output_coord: [1, 0, 0], formula_substituted: '4 × 1 − (-3) × 0',
    head_idx: 1, token_idx: 0, pair_idx: 0, dim_a: 0, dim_b: 2,
    x_a: 4, x_b: -3, theta: 1, angle: 0, cos: 1, sin: 0, out_a: 4, out_b: -3,
  }, title: 'RoPE', location: '维度对 0（0, 2）' },
  { result: {
    ...base, kind: 'softmax', output_coord: [0, 1, 2], formula_substituted: 'exp(-inf − 0) / 1',
    row_coord: [0, 1], col_idx: 2, raw_score: null, raw_score_special: '-inf',
    row_max: 0, shifted: null, shifted_special: '-inf', exp_val: 0, sum_exp: 1, prob: 0,
    row_top_entries: [{col_idx: 0, score: 0, prob: 1}], output_value: 0, reconstructed_sum: 0,
  }, title: 'Softmax', location: '行 [0, 1] · 列 2' },
  { result: {
    ...base, kind: 'elementwise', output_coord: [0, 2, 3], coord: [0, 2, 3], lhs_value: 1, rhs_value: null, scalar_const: null,
    scalar_const_special: '-inf', output_value: null, special: '-inf', reconstructed_sum: null,
    reconstructed_sum_special: '-inf', numerical_error: null, formula_substituted: '1 + (-inf)',
  }, title: 'Elementwise', location: '[0, 2, 3]' },
  { result: {
    ...base, kind: 'lookup', output_coord: [0, 5], formula_substituted: '嵌入权重[128, 5] = 4',
    token_idx: 0, token_id: 128, token_text: '春', dim_idx: 5, weight_row_index: 128,
  }, title: 'Lookup', location: '权重行 128 · 维度 5' },
  { result: {
    ...base, kind: 'moe_route', output_coord: [1, 2], formula_substituted: '(0.5 × 5) + (0.5 × 3)',
    token_idx: 1, dim_idx: 2, expert_logits: [0, 0], expert_probs: [0.5, 0.5],
    selected_experts: [1, 0], selected_weights: [0.5, 0.5], expert_outputs_at_dim: [5, 3], combined_value: 4,
  }, title: 'MoE', location: '入选专家 [1, 0]' },
];

describe('标量显微镜', () => {
  it.each(cases)('$title 保留后端代入算式、定位信息与误差，并渲染对应视图', ({result, title, location}) => {
    const summary = formatProvenance(result);
    expect(summary.title).toContain(title);
    expect(summary.location).toContain(location);
    expect(summary.formula).toBe(result.formula_substituted);
    expect(summary.error).toBe(result.numerical_error === null ? '不适用' : '0');
    expect(summary.output).toBe(result.special === '-inf' ? '−∞' : String(result.output_value));
    const markup = renderToStaticMarkup(createElement(ProvenancePanel, { result, op: ops[0] }));
    expect(markup).toContain(summary.title);
    expect(markup).toContain(result.formula_substituted);
  });
  it('使用后端误差，保留微小有效值和特殊值', () => {
    const result = cases[0].result;
    expect(formatProvenance({...result, numerical_error: 1e-14}).error).toBe('1e-14');
    expect(fieldText({scalar_const: null, scalar_const_special: '-inf'}, 'scalar_const')).toBe('−∞');
    expect(scalarText({value: null, special: 'nan'})).toBe('NaN');
    expect(scalarText(null, '+inf')).toBe('+∞');
    expect(chartNumber({value: null, special: '-inf'})).toBeNull();
    expect(chartNumber(0)).toBe(0);
  });
});
