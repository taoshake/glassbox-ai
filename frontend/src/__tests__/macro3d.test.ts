import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildCityLayout } from '../components/macro/cityLayout';
import { cityFrame,cityCorners } from '../components/macro/cityFrame';
import { PerspectiveCamera,Vector3 } from 'three';
import { cityWeightMembers } from '../workbenches/Macro3DWorkbench';
import { buildComputeGraph } from '../components/macro/graphBuilder';
import { describeSweep, pickSweepOp } from '../components/macro/sweepMath';
import { readSweep } from '../components/macro/sweepPlanes';
import { placeLabels } from '../components/macro/labelPlacement';
import type { OpRecord, Slot, TensorRef, TraceSummary } from '../types/api';

it('三维视角中相邻层投影重合时保留全部标签，并限制在画布内', () => {
  const anchors = [12, 14, 15, 17].map(y => ({ x: 15, y, width: 85, height: 20 }));
  const boxes = placeLabels(anchors, 140, 120);
  for (const [i, box] of boxes.entries()) {
    expect(box).not.toBeNull();
    expect(box!.x).toBeGreaterThanOrEqual(0);
    expect(box!.y + box!.height).toBeLessThanOrEqual(120);
    for (const other of boxes.slice(0, i)) {
      expect(box!.y + box!.height <= other!.y || other!.y + other!.height <= box!.y).toBe(true);
    }
  }
});

function tensor(id: string, shape: number[], role: TensorRef['role'] = 'activation'): TensorRef {
  return { tensor_id: id, name: id, role, shape, axis_names: [], dtype: 'float32', stats: null };
}
const input = (slot: string, tensor_id: string, source_tensor_id?: string): Slot => ({ slot, tensor_id, source_tensor_id });
const tensors: Record<string, TensorRef> = {};
const ops: OpRecord[] = [];

function record(layer: number | null, block: string, type: string, category: string, inputs: Slot[],
  shape = [3, 4], weightShape?: number[], attributes: Record<string, unknown> = {}) {
  const op_id = 'op_' + String(ops.length).padStart(3, '0');
  const id = `trace:${op_id}:out`;
  const parent_group = layer === null ? block : `layer_${layer}.${block}`;
  const params: OpRecord['params'] = [];
  if (weightShape) {
    const param_name = `${parent_group}.${type}.weight`;
    const tensor_id = 'model:param:' + param_name;
    params.push({ slot: 'weight', tensor_id, param_name });
    tensors[tensor_id] = tensor(tensor_id, weightShape, 'parameter');
  }
  const op: OpRecord = {
    op_id, op_index: ops.length, op_type: type, display_name: type, category, block, layer_idx: layer,
    parent_group, formula_latex: '', zh_explain: '', inputs, params, attributes, outputs: [input('out', id)],
    source_ref: { file: 'reference/minimind/model_minimind.py', start_line: 1, end_line: 1 },
    supports_provenance: true, duration_ms: 0.125,
    delta: { comparable: false, input_tensor_id: null, output_tensor_id: null, delta_tensor_id: null,
      l2_diff: null, mean_abs_diff: null, max_abs_diff: null, cosine_similarity: null, norm_ratio: null, top_changed: null },
  };
  tensors[id] = tensor(id, shape);
  ops.push(op);
  return { op, id };
}

// Keep both residual inputs, a reshaped operand, and both outputs of the RoPE table in this trace excerpt.
const embed = record(null, 'embedding', 'embed_lookup', 'lookup', [], [3, 4], [32, 4]);
const norm = record(0, 'input_layernorm', 'rmsnorm.scale', 'rmsnorm', [input('x_norm', embed.id)]);
const q = record(0, 'self_attn', 'attn.q_proj', 'matmul', [input('x', norm.id)], [3, 4], [4, 4]);
const k = record(0, 'self_attn', 'attn.k_proj', 'matmul', [input('x', norm.id)], [3, 2], [2, 4]);
const qView = 'trace:q_heads';
tensors[qView] = tensor(qView, [2, 3, 2], 'input');
const heads = record(0, 'self_attn', 'attn.q_norm', 'rmsnorm', [input('x', qView, q.id)], [2, 3, 2]);
const freqs = record(0, 'self_attn', 'attn.rope_freqs', 'rope', [], [3, 2]);
const cos = freqs.id, sin = 'trace:rope:sin';
freqs.op.outputs = [input('cos', cos), input('sin', sin)];
tensors[sin] = tensor(sin, [3, 2], 'buffer');
const rope = record(0, 'self_attn', 'attn.rope_q', 'rope',
  [input('x', heads.id), input('cos', cos), input('sin', sin)], [2, 3, 2]);
const repeatedKeys = 'trace:k_repeated', values = 'trace:v_repeated';
tensors[repeatedKeys] = tensor(repeatedKeys, [2, 3, 2]);
tensors[values] = tensor(values, [2, 3, 2]);
const qk = record(0, 'self_attn', 'attn.qk_matmul', 'matmul', [input('q', rope.id), input('k', repeatedKeys)], [2, 3, 3]);
const probability = record(0, 'self_attn', 'attn.softmax_prob', 'softmax', [input('scores', qk.id)], [2, 3, 3]);
const pv = record(0, 'self_attn', 'attn.pv_matmul', 'matmul', [input('p', probability.id), input('v', values)], [2, 3, 2]);
const concat = record(0, 'self_attn', 'attn.concat_heads', 'reshape', [input('x', pv.id)]);
const out = record(0, 'self_attn', 'attn.o_proj', 'matmul', [input('x', concat.id)], [3, 4], [4, 4]);
const residual1 = record(0, 'residual_1', 'residual.add_attn', 'elementwise', [input('lhs', embed.id), input('rhs', out.id)]);
const post = record(0, 'post_attention_layernorm', 'rmsnorm.scale', 'rmsnorm', [input('x_norm', residual1.id)]);
const up = record(0, 'mlp', 'ffn.up_proj', 'matmul', [input('x', post.id)], [3, 8], [8, 4]);
const down = record(0, 'mlp', 'ffn.down_proj', 'matmul', [input('x', up.id)], [3, 4], [4, 8]);
const residual2 = record(0, 'residual_2', 'residual.add_mlp', 'elementwise', [input('lhs', residual1.id), input('rhs', down.id)]);
const post1 = record(1, 'post_attention_layernorm', 'rmsnorm.scale', 'rmsnorm', [input('x_norm', residual2.id)]);
const routed = 'trace:routed';
tensors[routed] = tensor(routed, [1, 4], 'input');
const expert = record(1, 'mlp_moe', 'moe.expert.gate_proj', 'matmul', [input('x', routed, post1.id)],
  [1, 8], [8, 4], { expert_idx: 2, routed_tokens: [1] });
const combine = record(1, 'mlp_moe', 'moe.weighted_combine', 'moe_route', [input('expert_2', 'trace:expert_down')]);
const residual3 = record(1, 'residual_2', 'residual.add_mlp', 'elementwise', [input('lhs', post1.id), input('rhs', combine.id)]);
const normFinal = record(null, 'final_norm', 'rmsnorm.scale', 'rmsnorm', [input('x_norm', residual3.id)]);
const logits = record(null, 'lm_head', 'lm_head.proj', 'matmul', [input('x', normFinal.id)], [3, 32], [32, 4]);
record(null, 'sampling', 'sampling.raw_probs', 'softmax', [input('scores', 'trace:last_logits', logits.id)], [32]);
const trace = { ops, tensors } satisfies Pick<TraceSummary, 'ops' | 'tensors'>;

describe('分层计算图', () => {
  it('按记录顺序折叠层与全局阶段，保留组的末端输出及耗时', () => {
    const { nodes, edges } = buildComputeGraph({ ops: [...ops].reverse(), tensors }, 'macro');
    const ids = ['stage:embedding', 'layer:0', 'layer:1', 'stage:final_norm', 'stage:lm_head', 'stage:sampling'];
    expect(nodes.map(node => node.id)).toEqual(ids);
    expect(edges.map(edge => [edge.source, edge.target])).toEqual(ids.slice(1).map((next, i) => [ids[i], next]));
    expect(nodes[1].op).toBe(residual2.op);
    expect(nodes[1].output).toBe(tensors[residual2.id]);
    expect(nodes[1].durationMs).toBe(ops.filter(op => op.layer_idx === 0).length * 0.125);
  });

  it('拆出六个子模块，区分两条跳跃旁路与分支计算输出', () => {
    const { nodes, edges } = buildComputeGraph(trace, 'block');
    expect(nodes.filter(node => node.layer === 0).map(node => node.id)).toEqual(
      ['input_layernorm', 'self_attn', 'residual_1', 'post_attention_layernorm', 'mlp', 'residual_2'].map(block => 'layer:0:' + block));
    expect(nodes.find(node => node.id === 'layer:1:mlp_moe')?.ops).toContain(expert.op);
    const skips = edges.filter(edge => edge.residual && edge.target.startsWith('layer:0:'));
    expect(skips.map(edge => [edge.source, edge.target])).toEqual([
      ['stage:embedding', 'layer:0:residual_1'], ['layer:0:residual_1', 'layer:0:residual_2'],
    ]);
    expect(edges).toContainEqual(expect.objectContaining({ source: 'layer:0:self_attn', target: 'layer:0:residual_1', residual: false }));
    expect(edges.every(edge => edge.source !== edge.target)).toBe(true);
  });

  it('按真实张量来源连接原子算子，合并同一对算子之间的多个张量', () => {
    const { nodes, edges } = buildComputeGraph(trace, 'atomic');
    expect(nodes.map(node => node.op)).toEqual(ops);
    const dependencies = (target: OpRecord) => edges.filter(edge => edge.target === target.op_id).map(edge => edge.source);
    expect(dependencies(heads.op)).toEqual([q.op.op_id]);
    expect(dependencies(k.op)).toEqual([norm.op.op_id]);
    expect(dependencies(freqs.op)).toEqual([]);
    expect(dependencies(rope.op)).toEqual([heads.op.op_id, freqs.op.op_id]);
    expect(edges.find(edge => edge.source === freqs.op.op_id && edge.target === rope.op.op_id)?.tensorIds).toEqual([cos, sin]);
    expect(edges.find(edge => edge.source === residual1.op.op_id && edge.target === residual2.op.op_id)?.residual).toBe(true);
    expect(dependencies(expert.op)).toEqual([post1.op.op_id]);
  });

  it('指定单层时折叠相邻层，保留跨层依赖', () => {
    const { nodes, edges } = buildComputeGraph(trace, 'atomic', 1);
    expect(nodes.find(node => node.id === 'layer:0')?.ops).toContain(q.op);
    expect(nodes.some(node => node.id === q.op.op_id)).toBe(false);
    expect(nodes.some(node => node.id === expert.op.op_id)).toBe(true);
    expect(edges).toContainEqual(expect.objectContaining({ source: 'layer:0', target: post1.op.op_id, tensorIds: [residual2.id] }));
    expect(buildComputeGraph({ ops: [], tensors: {} }, 'atomic')).toEqual({ nodes: [], edges: [] });
  });
});

describe('张量城三维布局', () => {
  it.each([[990,430],[340,380],[1280,340]])('在 %i × %i 视口里完整收入楼体和底座，并为注释留白',(w,h)=>{
    const city=buildCityLayout(trace);
    const {direction,distance,target}=cityFrame(city,w,h,43);
    const camera=new PerspectiveCamera(43,w/h,.05,1000);
    camera.position.copy(direction).multiplyScalar(distance).add(target);
    camera.lookAt(target);
    camera.updateMatrixWorld();
    const projected=cityCorners(city).map(v=>new Vector3(...v).project(camera));
    const width=Math.max(...projected.map(p=>Math.abs(p.x)));
    const height=Math.max(...projected.map(p=>Math.abs(p.y)));
    expect(width).toBeLessThanOrEqual(.911);
    expect(height).toBeLessThanOrEqual(.811);
    expect(Math.max(width/.91,height/.81)).toBeCloseTo(1,5);
  });
  it('注意力概率优先关联同模块权重，无权重的残差模块回退到同层', () => {
    expect(cityWeightMembers(ops, probability.op)).toEqual([q.op, k.op, out.op]);
    expect(cityWeightMembers(ops, residual1.op)).toEqual([q.op, k.op, out.op, up.op, down.op]);
  });
  it('按执行顺序排列词嵌入、不同模型层与输出阶段，楼体坐标均落入对应基座', () => {
    const city = buildCityLayout({ ops: [...ops].reverse(), tensors });
    expect(city.decks.map(deck => deck.layer)).toEqual([null, 0, 1, null, null, null]);
    expect(city.blocks.flatMap(block => block.opIds).sort()).toEqual(ops.map(op => op.op_id).sort());
    for (const [index, deck] of city.decks.entries()) {
      if (index > 0) {
        const previous = city.decks[index - 1];
        expect(deck.z - deck.depth / 2).toBeGreaterThan(previous.z + previous.depth / 2);
      }
    }
    for (const block of city.blocks) {
      const [x, y, z] = block.position, [w, h, d] = block.size;
      expect(block.size.every(n => Number.isFinite(n) && n > 0)).toBe(true);
      expect(y - h / 2).toBeCloseTo(0);
      expect(city.decks.some(deck => deck.layer === block.op.layer_idx &&
        Math.abs(z - deck.z) + d / 2 <= deck.depth / 2 + 1e-10 && Math.abs(x) + w / 2 <= deck.width / 2)).toBe(true);
    }
    expect(buildCityLayout({ ops: [], tensors: {} }).bounds.depth).toBe(0);
  });

  it('区分 Q/K 权重墙、H × T × T 注意力体以及实际参与运算的专家', () => {
    const { blocks } = buildCityLayout(trace);
    const building = (op: OpRecord) => blocks.find(block => block.opIds.includes(op.op_id))!;
    expect(building(q.op)).toMatchObject({ kind: 'projection', tensorId: q.op.params[0].tensor_id });
    expect(building(k.op).position).not.toEqual(building(q.op).position);
    expect(building(qk.op)).toMatchObject({ kind: 'attention', tensorId: probability.id });
    expect(building(expert.op)).toMatchObject({ kind: 'expert', tensorId: expert.op.params[0].tensor_id });
    expect(building(expert.op).label).toContain('2');
    expect(blocks.filter(block => block.kind === 'expert')).toHaveLength(1);
  });

  it('增加活跃专家时扩展本层基座，保持下一层与专家阵列之间的间距', () => {
    const expertOps = Array.from({ length: 9 }, (_, i): OpRecord => ({
      ...expert.op, op_id: 'expert_' + i, op_index: i, attributes: { expert_idx: i },
    }));
    const { blocks, decks } = buildCityLayout({ tensors, ops: [...expertOps, { ...normFinal.op, op_index: 9 }] });
    const footprints = blocks.filter(block => block.kind === 'expert').map(block => block.position.join(','));
    expect(new Set(footprints).size).toBe(9);
    expect(decks[0].depth).toBeGreaterThan(buildCityLayout({ ops: [expert.op], tensors }).decks[0].depth);
    expect(decks[1].z - decks[1].depth / 2).toBeGreaterThan(decks[0].z + decks[0].depth / 2);
  });
});

describe('矩阵乘法扫掠', () => {
  afterEach(() => vi.unstubAllGlobals());
  it('默认选择第零层查询投影，并优先使用当前矩阵乘法的实际输入视图', () => {
    expect(pickSweepOp(trace, embed.op.op_id)).toBe(q.op);
    expect(pickSweepOp(trace, expert.op.op_id)).toBe(expert.op);
    expect(pickSweepOp({ ops: [embed.op], tensors }, null)).toBeUndefined();
    expect(describeSweep(trace, expert.op)).toMatchObject({
      m: 1, k: 4, n: 8, heads: 1, transposeRight: true, left: tensors[routed], output: tensors[expert.id],
    });
    expect(describeSweep(trace, k.op)?.right.tensor_id).toBe(k.op.params[0].tensor_id);
  });

  it('分别读取 QKᵀ 与 PV 的头、行、列和收缩维，拒绝不匹配的形状', () => {
    expect(describeSweep(trace, qk.op)).toMatchObject({ m: 3, k: 2, n: 3, heads: 2, transposeRight: true });
    expect(describeSweep(trace, pv.op)).toMatchObject({ m: 3, k: 3, n: 2, heads: 2, transposeRight: false });
    expect(describeSweep({ tensors: { ...tensors, [values]: tensor(values, [2, 2, 3]) } }, pv.op)).toBeUndefined();
  });

  it('对齐三块平面的原始坐标，按 W[j,k] 显示 Wᵀ[k,j]，直接读取 Y[i,j]', async () => {
    const left = tensor('sweep:X', [2, 33]), right = tensor('sweep:W', [18, 33], 'parameter');
    const output = tensor('sweep:Y', [2, 18]);
    const raw = new Map([left, right, output].map((ref, index) => [ref.tensor_id, {
      shape: ref.shape,
      data: Float32Array.from({ length: ref.shape[0] * ref.shape[1] }, (_, i) => index * 1024 - i / 4),
    }]));
    const fetcher = vi.fn(async (path: string) => {
      const url = new URL(path, 'http://localhost');
      const id = decodeURIComponent(url.pathname.split('/')[3]);
      const { shape, data } = raw.get(id)!;
      expect(url.searchParams.get('format')).toBe('binary');
      expect(url.searchParams.get('fixed_axes')).toBe('[]');
      expect(url.searchParams.get('downsample')).toBe('1');
      return new Response(data.slice().buffer, { headers: {
        'X-Tensor-Id': id, 'X-Tensor-Dtype': 'float32', 'X-Tensor-Shape': shape.join(','),
        'X-Slice-Shape': shape.join(','), 'X-Slice-Offsets': '0,0', 'X-Min-Finite': '', 'X-Max-Finite': '',
      } });
    });
    vi.stubGlobal('fetch', fetcher);
    const planes = await readSweep({ left, right, output, labels: ['X', 'Wᵀ', 'Y'], m: 2, k: 33, n: 18,
      heads: 1, transposeRight: true }, 0, new AbortController().signal);
    expect(fetcher).toHaveBeenCalledTimes(3);
    expect(planes.left).toMatchObject({ rows: 2, cols: 11, rowStep: 1, colStep: 3 });
    expect(planes.right).toMatchObject({ rows: 11, cols: 9, rowStep: 3, colStep: 2 });
    expect(planes.output).toMatchObject({ rows: 2, cols: 9, rowStep: 1, colStep: 2 });
    // Original i = 1, k = 6, j = 8 correspond to displayed indices 1, 2, 4.
    expect(planes.left.values[1 * 11 + 2]).toBe(raw.get(left.tensor_id)!.data[1 * 33 + 6]);
    expect(planes.right.values[2 * 9 + 4]).toBe(raw.get(right.tensor_id)!.data[8 * 33 + 6]);
    expect(planes.output.values[1 * 9 + 4]).toBe(raw.get(output.tensor_id)!.data[1 * 18 + 8]);
  });
});
