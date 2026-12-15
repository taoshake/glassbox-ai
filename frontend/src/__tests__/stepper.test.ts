import { describe, expect, it } from 'vitest';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { ModelLearningNote } from '../components/common/ModelLearningNote';
import { filterTape, tapeNeighbor } from '../workbenches/StepperWorkbench';
import { chartNumber, fieldText, formatProvenance, scalarText } from '../components/micro/provenanceFormat';
import { ProvenancePanel } from '../components/micro/ProvenancePanel';
import { VectorLesson } from '../components/micro/VectorLesson';
import { checkpointCursor, comparableVectorPair, coordinateKey, outputCursor, vectorValue, vectorWindow } from '../components/micro/vectorSlice';
import { buildInferenceTree, inferenceDiagram } from '../components/micro/inferenceGraph';
import { expertsAt, layerVectors } from '../components/micro/layerNetwork';
import { TrajectoryTracker } from '../components/inspector/TrajectoryTracker';
import type { CellResult, OpRecord, ProvenanceResult, TensorRef, TraceSummary } from '../types/api';

it('已训练提示展示训练步数和语料，不再使用警告色', () => {
  const banner = renderToStaticMarkup(createElement(ModelLearningNote, {state: {training_steps: 120, trained_corpus: '四季接龙'}}));
  expect(banner).toContain('data-tone="trained"');
  expect(banner).toContain('已在本程序训练 120 步（四季接龙）');
});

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

function tensor(tensor_id: string, shape: number[], axis_names: string[]): TensorRef {
  return { tensor_id, name: tensor_id, role: 'activation', dtype: 'float32', stats: null, shape, axis_names };
}

describe('推理子图', () => {
  it('每层网络从该层的真实输入、单头输出和残差取矩阵，专家只对应实际路由的位置', () => {
    const count = 3;
    const make = (index: number, kind: string, block: string, out: string) => ({
      ...operation(index, kind, '', 1, block, kind), outputs: [{slot: 'out', tensor_id: out}],
    });
    const mid = {...make(5, 'residual.add_attn', 'residual_1', 'mid'), inputs: [
      {slot: 'lhs', tensor_id: 'previous-layer'}, {slot: 'rhs', tensor_id: 'all-heads'},
    ]};
    const layerOps = [
      make(1,'rmsnorm.scale','input_layernorm','scaled'), make(2,'attn.softmax_prob','self_attn','probs'),
      make(3,'attn.pv_matmul','self_attn','head-outputs'), mid,
      {...make(6,'moe.expert.down_proj','mlp_moe','expert'), attributes: {expert_idx: 2, routed_tokens: [0,2]}},
      make(7,'moe.weighted_combine','mlp_moe','combined'), make(8,'residual.add_mlp','residual_2','next-layer'),
    ];
    const tensors = Object.fromEntries([
      ...['previous-layer','mid','combined','next-layer'].map(id => tensor(id, [count, 32], ['token','hidden'])),
      tensor('probs', [4,count,count], ['head','query_token','key_token']),
      tensor('head-outputs', [4,count,8], ['head','token','head_dim']),
    ].map(item => [item.tensor_id, item]));
    const tree = buildInferenceTree({ops:layerOps, tensors});
    const layer = tree.paths.get('layer:1')!.at(-1)!;
    const tokens = ['我','爱','数学'].map((display, id) => ({display,id,token:display,utf8_bytes:[],byte_length:0}));
    const network = layerVectors(layer, {tokens, tensors})!;
    expect(network.layerIndex).toBe(1);
    expect(network.checkpoints.map(item => item.tensor.tensor_id)).toEqual(['previous-layer','head-outputs','mid','combined','next-layer']);
    expect(network.heads).toBe(4);
    expect(expertsAt(network, 2)).toEqual([2]);
    expect(expertsAt(network, 1)).toEqual([]);
    expect(layerVectors(layer, {tokens, tensors: {...tensors, probs: tensor('probs', [4,2,2], ['head','query_token','key_token'])}})).toBeUndefined();
  });
  it('任意层数的原子运算都能从总图唯一到达，更多层收纳到同一子图', () => {
    const manyLayers = [...ops, ...[2, 3, 4].map(layer => ({...ops[1], layer_idx: layer, op_id: 'extra' + layer, op_index: 7.1 + layer / 10}))];
    const tree = buildInferenceTree({ops: manyLayers, tensors: {}});
    expect(tree.root.children.map(child => child.label)).toEqual(['词嵌入','Transformer 层','词元采样']);
    expect(tree.paths.get('layers')?.at(-1)?.children).toHaveLength(5);
    for (const op of manyLayers) {
      const path = tree.paths.get(op.op_id)!;
      expect(path.at(-1)?.ops).toEqual([op]);
      expect(path[0]).toBe(tree.root);
      for (let i = 1; i < path.length; i++) {
        const graph = inferenceDiagram(tree, path[i - 1]);
        expect(graph.targets.get(path[i].id)).toEqual({kind: 'group', id: path[i].id});
      }
    }
  });
  it('层输入的残差旁路和注意力两条查询／键支路均连接真实来源', () => {
    const make = (i: number, type: string, block: string, ins: [string, string][]) => ({
      ...operation(i, type, '', i ? 0 : null, block, type),
      inputs: ins.map(([slot, tensor_id]) => ({slot, tensor_id})), outputs: [{slot: 'out', tensor_id: 't' + i}],
    });
    const chain = [
      make(0, 'embed_lookup', 'embedding', []), make(1, 'rmsnorm.scale', 'input_layernorm', [['x','t0']]),
      make(2, 'attn.q_proj', 'self_attn', [['x','t1']]), make(3, 'attn.k_proj', 'self_attn', [['x','t1']]),
      make(4, 'attn.qk_matmul', 'self_attn', [['q','t2'],['k','t3']]),
      make(5, 'residual.add_attn', 'residual_1', [['lhs','t0'],['rhs','t4']]),
    ];
    const tree = buildInferenceTree({ops: chain, tensors: Object.fromEntries(chain.map((_, i) => [
      't' + i, tensor('t' + i, [2, 4], ['token','hidden']),
    ]))});
    const graph = inferenceDiagram(tree, tree.paths.get('layer:0')!.at(-1)!);
    expect(graph.nodes).toContainEqual(expect.objectContaining({id: 'tensor:t0', label: '层输入'}));
    expect(graph.edges).toContainEqual({source: 'tensor:t0', target: 'op_005', kind: 'residual'});
    expect(graph.targets.get('tensor:t0')).toMatchObject({kind: 'tensor', tensor: {tensor_id: 't0'}});
    const overview = inferenceDiagram(tree, tree.root);
    expect(overview.nodes.find(node => node.id === 'layer:0')).toMatchObject({
      preview: {nodes: graph.nodes.map(node => node.id), edges: graph.edges},
    });
    const attention = inferenceDiagram(tree, tree.paths.get('layer:0/self_attn')!.at(-1)!);
    expect(attention.nodes.find(node => node.id === 'tensor:t1')?.detail).toBe('归一化缩放后的向量 · [2 × 4]');
    expect(attention.edges).toContainEqual({source: 'op_002', target: 'op_004'});
    expect(attention.edges).toContainEqual({source: 'op_003', target: 'op_004'});
    expect(attention.edges).not.toContainEqual({source: 'op_002', target: 'op_003'});
  });
  it('算子子图使用本次记录的权重和全部输出槽', () => {
    const op = {...ops[6], params: [{slot: 'weight', tensor_id: 'snapshot1', param_name: 'model.test'}],
      outputs: [{slot: 'weights', tensor_id: 'a'}, {slot: 'indices', tensor_id: 'b'}]};
    const tree = buildInferenceTree({ops: [op], tensors: { snapshot1: tensor('snapshot1', [4, 2], ['expert','hidden']) }});
    const graph = inferenceDiagram(tree, tree.paths.get(op.op_id)!.at(-1)!);
    expect(graph.targets.get('param:0')).toMatchObject({kind: 'tensor', tensor: {tensor_id: 'snapshot1'}});
    expect(graph.targets.get('out:1')).toEqual({kind: 'values', slot: 1});
    expect(graph.edges).toContainEqual({source: 'compute', target: 'out:0'});
    expect(graph.edges).toContainEqual({source: 'compute', target: 'out:1'});
  });
  it('专家的输入来自按词元聚集的隐藏状态，路由权重直接送到汇总', () => {
    const source = {...ops[0], outputs: [{slot: 'out', tensor_id: 'hidden'}]};
    const router = {...ops[6], inputs: [{slot: 'x', tensor_id: 'hidden'}], outputs: [{slot: 'weights', tensor_id: 'weights'}]};
    const expert = {...ops[7], attributes: {expert_idx: 3}, inputs: [{slot: 'x', tensor_id: 'gathered', source_tensor_id: 'hidden'}],
      outputs: [{slot: 'out', tensor_id: 'expertOut'}]};
    const combine = {...ops[7], op_id: 'merge', op_index: 8, op_type: 'moe.weighted_combine',
      inputs: [{slot: 'weights', tensor_id: 'weights'}, {slot: 'expert_3', tensor_id: 'expertOut'}]};
    const tree = buildInferenceTree({ops: [source, router, expert, combine], tensors: {hidden: tensor('hidden', [2, 8], ['token','hidden'])}});
    const graph = inferenceDiagram(tree, tree.paths.get('layer:1/mlp_moe')!.at(-1)!);
    expect(graph.edges).toContainEqual({source: 'tensor:hidden', target: expert.op_id});
    expect(graph.edges).toContainEqual({source: router.op_id, target: 'merge'});
    expect(graph.edges).toContainEqual({source: expert.op_id, target: 'merge'});
    expect(graph.edges).not.toContainEqual({source: router.op_id, target: expert.op_id});
  });
});

describe('推理向量坐标', () => {
  it('词元追踪的首屏直达所选词元的第一个网络，维度和表格按需展开', () => {
    const tokens = ['我','爱'].map((display,id) => ({id, display, token:display, utf8_bytes:[], byte_length:0}));
    const trace: TraceSummary = {trace_id:'trace', model_id:'model', text:'我爱', total_ops:0, tokens,
      ops:[], tensors:{}, timing_ms:0,
      next_token:{...tokens[0],sampled_token_id:0,sampled_token_text:'我',sampled_prob:1,prob:1,top_candidates:[]}};
    const html = renderToStaticMarkup(createElement(TrajectoryTracker, {trace, initialToken:1, onSelectOp:()=>{},
      networkEntry:{layerNumber:1,open:()=>{}}}));
    expect(html).toContain('在第 1 层网络中看「爱」');
    expect(html).toContain('第 2 个 · 爱');
    expect(html).toContain('查看跨层数值和变化曲线');
    expect(html).not.toContain('检查范围');
    expect(html).not.toContain('<table');
  });
  it('普通算子入口只呈现选中的输出矩阵；定位具体维度时才展开单行的表', () => {
    const x = tensor('input', [3, 32], ['token','hidden']);
    const y = tensor('output', [3, 32], ['token','query_feature']);
    const op = {...ops[1], inputs:[{slot:'x',tensor_id:x.tensor_id}], outputs:[{slot:'out',tensor_id:y.tensor_id}]};
    const tokens = ['我','爱','数学'].map((display,id) => ({id, display, token:display, utf8_bytes:[], byte_length:0}));
    const trace: TraceSummary = {trace_id:'trace',model_id:'model',text:'我爱数学',total_ops:1,tokens,ops:[op],
      tensors:{input:x,output:y},timing_ms:0,
      next_token:{...tokens[0],sampled_token_id:0,sampled_token_text:'我',sampled_prob:1,prob:1,top_candidates:[]}};
    const noChange = () => {};
    const props = {trace,op,cursor:{token:1},onMove:noChange,outputIndex:0,onOutputChange:noChange,
      onInspect:noChange,selected:null,closeInspect:noChange,fullPrecision:false,onPrecision:noChange};
    const first = renderToStaticMarkup(createElement(VectorLesson, props));
    expect(first).toContain('输出矩阵');
    expect(first).toContain('查看向量数值');
    expect(first).not.toContain('<table');
    const opened = renderToStaticMarkup(createElement(VectorLesson, {...props, initialVectorOpen:true}));
    expect(opened.match(/<table\b/g)).toHaveLength(1);
    expect(opened).toContain('展开全部维度');
  });
  it('从热图或数值明细选格后，矩阵仍指向同一头、词元和键位置', () => {
    const scores = tensor('qk', [4, 3, 3], ['head', 'query_token', 'key_token']);
    const position = outputCursor(scores, ops[3], 'out', [2, 1, 0]);
    expect(position).toEqual({head: 2, token: 1, 'page:key_token': 0});
    expect(vectorWindow(scores, ops[3], 'out', position).fixed).toEqual([2, 1]);
    expect(outputCursor(scores, ops[3], 'out', [2, 3, 0])).toEqual({});
  });
  it('专家小矩阵选中的行保留原句词元编号，一维词表只选择列', () => {
    const activation = tensor('expert', [2, 32], ['routed_token', 'hidden']);
    const op = {...ops[7], attributes: {expert_idx: 2, routed_tokens: [3, 1]}};
    const position = outputCursor(activation, op, 'out', [1, 22]);
    expect(position).toEqual({token: 1, 'routed_token:2': 1, 'page:hidden': 22});
    expect(vectorWindow(activation, op, 'out', position)).toMatchObject({fixed:[1], start:16});
    expect(outputCursor(tensor('probs', [6400], ['vocab']), ops[8], 'out', [4300])).toEqual({'page:vocab':4300});
  });
  it('从词元轨迹返回时还原原始词元、专家内行号和所选维度', () => {
    const op = {...ops[7], attributes: {expert_idx: 2, routed_tokens: [3, 5]}};
    expect(checkpointCursor({}, op, 5, 13)).toEqual({token: 5, 'routed_token:2': 1, 'page:hidden': 13});
    expect(vectorWindow(tensor('routed', [2, 32], ['routed_token', 'hidden']), op, 'out', {token: 5})).toMatchObject({fixed: [1]});
  });
  it('简写和完整显示使用同一个浮点值，并保留特殊值', () => {
    const value = Math.fround(-0.00123456789);
    expect(vectorValue(value, false)).toBe('-0.00123457');
    expect(vectorValue(value, true)).toBe(String(value));
    expect(vectorValue(-Infinity, false)).toBe('−∞');
    expect(vectorValue(NaN, false)).toBe('NaN');
    expect(vectorValue(-0, false)).toBe('−0');
  });
  it('读取选择的注意力头与词元，并允许看到末页最后一项', () => {
    const ref = tensor('out', [3, 8, 30], ['head', 'query_token', 'key_token']);
    expect(vectorWindow(ref, ops[3], 'out', {head: 2, token: 5, 'page:key_token': 29})).toMatchObject({
      fixed: [2, 5], start: 16, end: 30, extent: 30,
    });
    expect(coordinateKey('token', ops[3], 'q')).toBe('token');
    expect(coordinateKey('token', ops[3], 'k')).toBe('key_token');
  });
  it('单维张量不固定轴；切换到较小张量后所选位置保持合法', () => {
    expect(vectorWindow(tensor('p', [1], ['vocab']), ops[8], 'out', {'page:vocab': 6345})).toMatchObject({
      fixed: [], start: 0, end: 1,
    });
    expect(vectorWindow(tensor('kv', [2, 10, 8], ['kv_head', 'token', 'head_dim']), ops[2], 'x', {kv_head: 3, token: 40})).toMatchObject({
      fixed: [1, 9], start: 0, end: 8,
    });
  });
  it('只配对后端指定的张量及语义一致的坐标', () => {
    const op = {...ops[4], delta: {...ops[4].delta, comparable: true, input_tensor_id: 'lhs', output_tensor_id: 'out'}};
    const input = tensor('lhs', [2, 8], ['token', 'hidden']);
    const output = {...input, tensor_id: 'out'};
    expect(comparableVectorPair(op, input, output)).toBe(true);
    expect(comparableVectorPair(op, {...input, tensor_id: 'rhs'}, output)).toBe(false);
    expect(comparableVectorPair(op, input, {...output, axis_names: ['token', 'query_feature']})).toBe(false);
    expect(comparableVectorPair(op, input, {...output, shape: [2, 1]})).toBe(false);
  });
});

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
  it('归一化给负数加括号，取倒数时标出当前输出', () => {
    const baseResult = cases[1].result;
    if (baseResult.kind !== 'rmsnorm') throw new Error('需要归一化样例');
    const result = { ...baseResult, x_val: -2, x_norm: -1, y_val: -4, formula_substituted: '-2²' };
    const square = renderToStaticMarkup(createElement(ProvenancePanel, { result, op: { ...ops[1], op_type: 'rmsnorm.pow2' } }));
    expect(square).toContain('(-2)²');
    expect(square).not.toContain('-2²');
    expect(square).toContain('分量平方<small> · 当前输出');
    const inverse = renderToStaticMarkup(createElement(ProvenancePanel, {
      result: { ...result, output_value: 0.5, reconstructed_sum: 0.5, formula_substituted: '1 / √(4 + 0)' },
      op: { ...ops[1], op_type: 'rmsnorm.rsqrt' },
    }));
    expect(inverse).toContain('加上小量，再开方取倒数<small> · 当前输出');
    expect(inverse).toContain('1 / √(4 + 0) ≈ 0.5');
    expect(inverse.match(/aria-current="step"/g)).toHaveLength(1);
  });
  it('注意力加权求和按词元解释贡献，概率表区分位置和词元编号', () => {
    const pv = renderToStaticMarkup(createElement(ProvenancePanel, {
      result: { ...cases[0].result, output_coord: [0, 1, 0] }, op: { ...ops[3], op_type: 'attn.pv_matmul' },
    }));
    expect(pv).toContain('先看第 1 个词元的贡献');
    expect(pv).toContain('第 1 个分量（编号 0）');
    const probability = (op_type: string) => renderToStaticMarkup(createElement(ProvenancePanel, {
      result: cases[3].result, op: { ...ops[3], op_type },
    }));
    expect(probability('attn.softmax_prob')).toContain('<th>词元位置</th>');
    expect(probability('moe.router_softmax')).toContain('<th>专家编号</th>');
    expect(probability('sampling.final_probs')).toContain('<th>词元编号</th>');
  });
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
