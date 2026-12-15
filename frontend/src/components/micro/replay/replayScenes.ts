import { fetchTensorSlice } from '../../../api/client';
import type { OpRecord, ProvenanceResult, Slot, TensorRef, TraceSummary } from '../../../types/api';
import { axisIndex, coordinateKey, type VectorCursor } from '../vectorSlice';
import { exactScalar } from '../../common/ScalarFormat';
import { scalarText } from '../provenanceFormat';
import { genericReplayPlan } from './replayData';
import type { ReplayContext, ReplayPlan, ReplayPlaneSpec } from './replayTypes';

/** Keep this list in trace order; repeated layers still use the actual tape. */
export const attentionSequence = [
  'attn.qk_matmul', 'attn.qk_scale', 'attn.causal_mask', 'attn.softmax_max',
  'attn.softmax_exp', 'attn.softmax_prob', 'attn.pv_matmul',
] as const;

const projectionSuffixes = ['gate_proj', 'up_proj', 'down_proj'];
const gateSuffixes = ['sigmoid', 'silu', 'swiglu_mul'];
const ffnTypes = (suffixes: string[]) => ['ffn', 'moe.expert'].flatMap(prefix => suffixes.map(s => prefix + '.' + s));
export const replayFamilies = {
  lookup: ['embed_lookup'],
  projection: ['attn.q_proj', 'attn.k_proj', 'attn.v_proj', 'attn.o_proj', 'lm_head.proj',
    'moe.router_logits', ...ffnTypes(projectionSuffixes)],
  attention: [...attentionSequence],
  norm: ['rmsnorm.pow2', 'rmsnorm.mean', 'rmsnorm.rsqrt', 'rmsnorm.normalize', 'rmsnorm.scale', 'attn.q_norm', 'attn.k_norm'],
  rope: ['attn.rope_freqs', 'attn.rope_q', 'attn.rope_k'],
  reshape: ['attn.gqa_repeat_k', 'attn.gqa_repeat_v', 'attn.concat_heads'],
  residual: ['residual.add_attn', 'residual.add_mlp'],
  gate: ffnTypes(gateSuffixes),
  moe: ['moe.router_softmax', 'moe.topk_select', 'moe.weighted_combine'],
  sampling: ['sampling.raw_probs', 'sampling.temperature', 'sampling.repetition_penalty',
    'sampling.top_k', 'sampling.top_p', 'sampling.final_probs'],
};

export type ReplayFamily = keyof typeof replayFamilies | 'generic';
const familyByType = new Map<string, ReplayFamily>();
for (const family of Object.keys(replayFamilies) as (keyof typeof replayFamilies)[]) {
  for (const opType of replayFamilies[family]) familyByType.set(opType, family);
}
export function replayFamily(opType: string): ReplayFamily { return familyByType.get(opType) ?? 'generic'; }

export const familyLabels: Record<ReplayFamily, string> = {
  lookup: '词嵌入查表', projection: '向量投影', attention: '注意力计算', norm: '均方根归一化',
  rope: '旋转位置编码', reshape: '注意力头与轴变换', residual: '残差相加', gate: '前馈门控',
  moe: '专家路由', sampling: '候选与采样', generic: '通用张量切片',
};

/** Summarize the original key axis, without dropping masked entries. */
export function summarizeAttentionRow(row: Float32Array) {
  let sum = 0, max = -Infinity, maxIndex = -1;
  for (let k = 0; k < row.length; k++) {
    const v = row[k];
    if (Number.isNaN(v)) return { count: row.length, sum: NaN, max: NaN, maxIndex: -1 };
    sum += v;
    if (maxIndex < 0 || v > max) { max = v; maxIndex = k; }
  }
  return {count: row.length, sum, max, maxIndex};
}

export function originalRoutedToken(op: OpRecord, localIndex: number) {
  const positions = op.attributes.routed_tokens;
  return Array.isArray(positions) && Number.isInteger(positions[localIndex]) ? Number(positions[localIndex]) : undefined;
}

export async function readFullKeyRow(ref: TensorRef, head: number, query: number, signal: AbortSignal) {
  if (ref.axis_names.join() !== 'head,query_token,key_token') throw new Error('注意力张量缺少头、查询词元或键词元轴。');
  const width = ref.shape[2];
  const row = new Float32Array(width);
  for (let start = 0; start < width; start += 65536) {
    signal.throwIfAborted();
    const end = Math.min(width, start + 65536);
    const block = await fetchTensorSlice(ref.tensor_id, {fixed_axes: [head, query], col_start: start, col_end: end});
    signal.throwIfAborted();
    if (block.offsets[0] !== start || block.data.length !== end - start) throw new Error('注意力行切片的坐标或长度不一致。');
    row.set(block.data, start);
  }
  return row;
}

function safeIndex(index: number, size: number) {
  return Math.max(0, Math.min(size - 1, Number.isInteger(index) ? index : 0));
}

/** Source cell at the intersection of the selected output and a chosen
 * contraction component. All returned coordinates refer to the stored view. */
export function operandCoordinate(
  trace: TraceSummary, op: OpRecord, output: TensorRef, coord: number[], binding: Slot,
  ref: TensorRef, parameter: boolean, cursor: VectorCursor,
): number[] | null {
  const indexOf = (axis: string) => {
    const i = output.axis_names.indexOf(axis);
    return i >= 0 ? coord[i] : undefined;
  };
  const token = indexOf('query_token') ?? indexOf('token') ?? cursor.token ?? 0;
  const head = indexOf('head') ?? indexOf('kv_head') ?? cursor.head ?? 0;
  const channel = coord.at(-1) ?? 0;
  const key = indexOf('key_token') ?? cursor['page:key_token'] ?? cursor.key_token ?? 0;
  const family = replayFamily(op.op_type);
  const clampCoord = (values: number[]) => values.map((v, i) => safeIndex(v, ref.shape[i]));

  if (op.op_type === 'embed_lookup') {
    return clampCoord(parameter ? [trace.tokens[token].id, channel] : [token]);
  }
  if (family === 'projection') {
    const x = trace.tensors[op.inputs[0]?.tensor_id];
    const inputColumn = cursor['page:' + x?.axis_names.at(-1)] ?? 0;
    return clampCoord(parameter ? [channel, inputColumn] : [coord[0], inputColumn]);
  }
  if (op.op_type === 'attn.qk_matmul') {
    return clampCoord([head, binding.slot === 'k' ? key : token, cursor['page:head_dim'] ?? 0]);
  }
  if (op.op_type === 'attn.pv_matmul') {
    return clampCoord(binding.slot === 'p' ? [head, token, key] : [head, key, channel]);
  }
  if (op.op_type.startsWith('attn.gqa_repeat_')) {
    const repeat = Number(op.attributes.n_rep);
    return clampCoord([Math.floor(head / repeat), token, channel]);
  }
  if (op.op_type === 'attn.concat_heads') {
    const headWidth = ref.shape[2];
    return clampCoord([Math.floor(channel / headWidth), token, channel % headWidth]);
  }
  if (op.op_type === 'moe.weighted_combine' && ref.axis_names[0] === 'routed_token') {
    const producer = trace.ops.find(step => step.outputs.some(s => s.tensor_id === binding.tensor_id));
    const positions = producer?.attributes.routed_tokens;
    const local = Array.isArray(positions) ? positions.indexOf(token) : -1;
    return local < 0 ? null : clampCoord([local, channel]);
  }
  return ref.axis_names.map((axis, i) => {
    const shared = indexOf(axis);
    if (shared !== undefined) return safeIndex(shared, ref.shape[i]);
    const cursorKey = coordinateKey(axis, op, binding.slot);
    if (i === ref.axis_names.length - 1) return safeIndex(cursor['page:' + cursorKey] ?? cursor[cursorKey] ?? 0, ref.shape[i]);
    return axisIndex(axis, ref.shape[i], op, binding.slot, cursor);
  });
}

const inputTitles: Record<string,string> = {
  ids: '输入词元编号', x: '输入向量', q: '查询 Q', k: '键 K', v: '值 V',
  p: '注意力概率 P', scores: '输入分数', exp: '平移后的指数', row_max: '行最大值',
  cos: '位置余弦', sin: '位置正弦', lhs: '左侧输入', rhs: '右侧输入', gate: '门控分数',
  sigmoid: '门控开度', probs: '专家概率', weights: '选中专家的权重', indices: '选中专家的编号',
  mean_sq: '平方均值', x_sq: '各分量的平方', x_norm: '归一化后的向量', rsqrt: '均方根倒数',
};
const outputTitles: Record<string,string> = {
  embed_lookup: '查出的词向量', 'attn.qk_matmul': '查询 × 键 · 原始分数', 'attn.qk_scale': '缩放后的分数',
  'attn.causal_mask': '带因果掩码的分数', 'attn.softmax_max': '每个查询位置的行最大值',
  'attn.softmax_exp': '减去行最大值后的指数', 'attn.softmax_prob': '各词元获得的注意力',
  'attn.pv_matmul': '加权求和后的头内分量', 'attn.concat_heads': '拼接后的词元向量',
  'moe.weighted_combine': '专家加权后送回原位置', 'sampling.final_probs': '最终候选概率',
};

function fact(plan: ReplayPlan, label: string, value: string | number) {
  (plan.facts ??= []).push({label, value: typeof value === 'number' ? exactScalar(value) : value});
}

function currentPlanes(ctx: ReplayContext, family: ReplayFamily) {
  const {op, coord, trace} = ctx;
  const selected = op.outputs[ctx.slot];
  const out = trace.tensors[selected.tensor_id];
  const inputs: ReplayPlaneSpec[] = [];
  for (const [role, slots] of [['input', op.inputs], ['parameter', op.params]] as const) {
    for (const slot of slots) {
      const ref = trace.tensors[slot.tensor_id];
      if (!ref) throw new Error(`记录中缺少 ${slot.slot} 的张量信息。`);
      const position = operandCoordinate(trace, op, out, coord, slot, ref, role === 'parameter', ctx.cursor);
      // Weighted-combine recorded a separate local input for each active expert.
      // If this particular token was not routed to it, there is no source row.
      if (!position) continue;
      const expert = /^expert_(\d+)$/.exec(slot.slot);
      const title = role === 'parameter' ? (family === 'lookup' ? '词嵌入权重表' : '本次使用的权重')
        : expert ? `专家 ${expert[1]} 的输出` : inputTitles[slot.slot] ?? slot.slot;
      inputs.push({key: role + ':' + slot.slot, role, slot: slot.slot, ref, title, coord: position, mark: 'cell'});
    }
  }
  const title = op.op_type === 'moe.topk_select'
    ? (selected.slot === 'indices' ? '入选专家编号' : '入选专家权重')
    : op.op_type === 'attn.rope_freqs' ? (selected.slot === 'cos' ? '位置余弦' : '位置正弦')
    : outputTitles[op.op_type] ?? '本步输出';
  const output: ReplayPlaneSpec = {key: 'output:' + selected.slot, role:'output', title, slot:selected.slot,
    ref:out, coord:[...coord], mark:'cell'};
  return {inputs, output};
}

function scoreMagnitude(ctx: ReplayContext) {
  for (let i = ctx.trace.ops.findIndex(item => item.op_id === ctx.op.op_id); i >= 0; i--) {
    const score = ctx.trace.ops[i];
    if (score.layer_idx === ctx.op.layer_idx && score.block === ctx.op.block && score.op_type === 'attn.qk_matmul') {
      return ctx.trace.tensors[score.outputs[0]?.tensor_id]?.stats?.abs_max;
    }
  }
}

async function attentionPlan(ctx: ReplayContext, plan: ReplayPlan, output: ReplayPlaneSpec, signal: AbortSignal) {
  const {op, coord, trace} = ctx;
  const [h, q, d] = coord;
  const type = op.op_type;
  const magnitude = scoreMagnitude(ctx);
  const scoreSteps = ['attn.qk_matmul','attn.qk_scale','attn.causal_mask','attn.softmax_max'];
  if (magnitude != null) {
    if (scoreSteps.includes(type)) output.scale = magnitude;
    for (const plane of plan.planes) {
      if (plane.slot === 'scores' || plane.slot === 'row_max' ||
          (plane.slot === 'x' && (type === 'attn.qk_scale' || type === 'attn.causal_mask'))) plane.scale = magnitude;
    }
  }
  if (scoreSteps.includes(type) && magnitude != null) fact(plan, '共用分数纵轴', `±${exactScalar(magnitude)}`);
  const tokenName = (i: number) => `第 ${i+1} 个「${trace.tokens[i]?.display ?? ''}」`;
  fact(plan, '查询位置', tokenName(q));
  if (type === 'attn.qk_matmul' || type === 'attn.pv_matmul') {
    for (const plane of plan.planes.filter(p => p.role === 'input')) {
      plane.mark = plane.slot === 'v' ? 'column' : 'row';
    }
    if (type === 'attn.qk_matmul') fact(plan, '键位置', tokenName(d));
    else fact(plan, '头内输出分量', d);
  } else output.mark = 'row';
  if (type === 'attn.qk_scale' && typeof op.attributes.divisor === 'number') fact(plan, '记录的除数 √Dₕ', op.attributes.divisor);
  if (type === 'attn.causal_mask') {
    fact(plan, '当前格', d > q ? '键在查询之后，分数被遮为 −∞' : '查询可以读取这个键');
  }
  if (type === 'attn.softmax_max') {
    const scores = plan.planes.find(p => p.slot === 'scores')!;
    const row = await readFullKeyRow(scores.ref, h, q, signal);
    const {max, maxIndex} = summarizeAttentionRow(row);
    if (maxIndex >= 0) {
      scores.coord = [h,q,maxIndex];
      scores.highlights = [[h,q,maxIndex]];
      scores.mark = 'row';
      fact(plan, '一个达到最大值的位置', tokenName(maxIndex));
    }
    fact(plan, '整行最大值', max);
    fact(plan, '归约方向', `${row.length} 个键分数 → 1 个标量`);
  }
  if (type === 'attn.softmax_exp') {
    output.scale = 1;
    fact(plan, '指数变换', '每个分数减去本行最大值再取指数；输入为 −∞ 的位置得到 0。');
  }
  if (type === 'attn.softmax_prob') {
    const row = await readFullKeyRow(output.ref, h, q, signal);
    output.scale = 1;
    const exponent = plan.planes.find(p => p.slot === 'exp');
    if (exponent) exponent.scale = 1;
    fact(plan, `整行概率和（全部 ${row.length} 项）`, summarizeAttentionRow(row).sum);
    fact(plan, '概率纵轴', '0 到 1');
  }
}

function routingPlan(ctx: ReplayContext, plan: ReplayPlan, result: ProvenanceResult | undefined) {
  if (result?.kind !== 'moe_route') return;
  const {op, coord} = ctx;
  const selected = result.selected_experts;
  fact(plan, '本词元实际入选的专家', selected.join('、'));
  fact(plan, '与各专家对应的权重', result.selected_weights.map(v => scalarText(v)).join('、'));
  if (op.op_type === 'moe.topk_select') {
    const probs = plan.planes.find(p => p.slot === 'probs');
    if (probs) {
      probs.coord = [coord[0], selected[coord[1]]];
      probs.highlights = selected.map(expert => [coord[0],expert]);
    }
    fact(plan, '当前入选槽位', `第 ${coord[1] + 1} 个入选位置，对应专家 ${selected[coord[1]]}`);
  } else {
    for (const plane of plan.planes) {
      if (plane.slot === 'weights' || plane.slot === 'indices') plane.mark = 'row';
      if (/^expert_\d+$/.test(plane.slot)) {
        const slot = selected.indexOf(Number(plane.slot.slice('expert_'.length)));
        fact(plan, plane.title, `专家内部第 ${plane.coord[0] + 1} 行 · 分量 ${coord[1]}`);
        if (slot >= 0) plane.title += ` × ${scalarText(result.selected_weights[slot])}`;
      }
    }
  }
}

export async function buildReplayScene(ctx: ReplayContext, provenance: ProvenanceResult | undefined, signal: AbortSignal): Promise<ReplayPlan> {
  signal.throwIfAborted();
  const {trace, op, coord} = ctx;
  if (op.attributes.surgery_modified) {
    return {...genericReplayPlan(ctx), title: '干预后的张量切片',
      explanation: '这一步的输出经过手术台干预。图中展示该次记录实际保存的输入、权重和输出。'};
  }
  const family = replayFamily(op.op_type);
  if (family === 'generic') return genericReplayPlan(ctx);
  const {inputs, output} = currentPlanes(ctx, family);
  const plan: ReplayPlan = {family, title: familyLabels[family], explanation: op.zh_explain, planes: [...inputs,output],
    connections: inputs.map(input => [input.key, output.key])};
  for (const plane of plan.planes) {
    if (plane.ref.role === 'probs' || plane.slot === 'probs' || plane.slot === 'weights' && family === 'moe') plane.scale = 1;
  }
  const last = coord.at(-1) ?? 0;
  if (family === 'attention') await attentionPlan(ctx, plan, output, signal);
  if (family === 'projection') {
    inputs.forEach(plane => {plane.mark = 'row';});
    fact(plan, '点积配对', `取输入第 ${coord[0] + 1} 行，乘以权重表第 ${last + 1} 行并求和。`);
  }
  if (family === 'lookup') {
    const weight = inputs.find(p => p.role === 'parameter');
    if (weight) weight.mark = 'row';
    fact(plan, '查表行索引', trace.tokens[coord[0]].id);
    fact(plan, '对应词元', trace.tokens[coord[0]].display);
  }
  if (family === 'reshape') {
    const source = inputs[0];
    fact(plan, '输入坐标 → 输出坐标', `[${source.coord.join(', ')}] → [${coord.join(', ')}]`);
    if (op.op_type === 'attn.concat_heads') fact(plan, '列的来处', `第 ${source.coord[0] + 1} 个头的分量 ${source.coord[2]}`);
    else fact(plan, '共享键值头', `每 ${op.attributes.n_rep} 个查询头读取同一键值头。`);
  }
  if (family === 'norm') {
    if (op.op_type === 'rmsnorm.mean' || op.op_type === 'attn.q_norm' || op.op_type === 'attn.k_norm') inputs[0].mark = 'row';
    if (provenance?.kind === 'rmsnorm') {
      fact(plan, '本行平方均值', scalarText(provenance.mean_sq));
      fact(plan, '均方根倒数', scalarText(provenance.rsqrt));
    }
  }
  if (family === 'rope') {
    if (provenance?.kind === 'rope') {
      const r = provenance;
      const prefix = coord.slice(0,-1);
      const pair = [[...prefix,r.dim_a],[...prefix,r.dim_b]];
      inputs[0].highlights = pair;
      output.highlights = pair;
      if (r.angle != null && r.x_a != null && r.x_b != null && r.out_a != null && r.out_b != null) {
        plan.rotation = {x:r.x_a,y:r.x_b,outX:r.out_a,outY:r.out_b,angle:r.angle};
      }
      fact(plan, '配对的原始维度', `${r.dim_a} 和 ${r.dim_b}`);
      fact(plan, '本位置的旋转角（弧度）', scalarText(r.angle));
    } else if (op.op_type === 'attn.rope_freqs') {
      const inv = op.attributes.inv_freqs;
      if (Array.isArray(inv) && inv.length && typeof inv[last % inv.length] === 'number') {
        fact(plan, '位置 × 记录的频率（弧度）', coord[0] * inv[last % inv.length]);
      }
    }
  }
  if (family === 'residual' || family === 'gate') {
    inputs.forEach(p => { p.mark = 'cell'; });
    if (op.op_type.endsWith('.sigmoid')) output.scale = 1;
    if (op.op_type.endsWith('.silu')) fact(plan, '门控规则', '将该通道的门控分数乘以它的 sigmoid 开度。');
  }
  if (family === 'residual' || family === 'reshape') {
    const bounds = plan.planes.map(p => p.ref.stats?.abs_max);
    if (bounds.every((v): v is number => v != null)) {
      const common = Math.max(...bounds);
      plan.planes.forEach(p => {p.scale = common;});
    }
  }
  if (op.op_type.startsWith('moe.expert.')) {
    const token = originalRoutedToken(op, coord[0]);
    fact(plan, '当前专家', Number(op.attributes.expert_idx));
    if (token !== undefined) fact(plan, '路由行映射', `专家内第 ${coord[0] + 1} 行 ← 原句第 ${token + 1} 个词元「${trace.tokens[token]?.display ?? ''}」`);
  }
  if (family === 'moe') routingPlan(ctx, plan, provenance);
  if (family === 'sampling') {
    const attrs = op.attributes, stats = output.ref.stats;
    if (op.op_type === 'sampling.temperature') fact(plan, '本步温度', attrs.do_sample ? Number(attrs.temperature) : '贪心选择，保留原分数');
    if (op.op_type === 'sampling.repetition_penalty') fact(plan, '重复惩罚系数', Number(attrs.repetition_penalty));
    if (op.op_type === 'sampling.top_k') fact(plan, '保留候选数设置 K', Number(attrs.top_k));
    if (op.op_type === 'sampling.top_p') fact(plan, '累计概率阈值 P', Number(attrs.top_p));
    if (op.op_type === 'sampling.top_k' || op.op_type === 'sampling.top_p') {
      if (stats) fact(plan, '本步输出中已过滤的候选', `${stats.neg_inf_count} / ${stats.numel}`);
    }
    if (op.op_type === 'sampling.final_probs') {
      output.highlights = [[trace.next_token.sampled_token_id]];
      fact(plan, '本次最终选中', `「${trace.next_token.sampled_token_text}」 · 词元编号 ${trace.next_token.sampled_token_id}`);
      const greedy = trace.ops.find(step=>step.op_type==='sampling.temperature')?.attributes.do_sample===false;
      fact(plan, greedy ? '该候选的模型概率（取最高分）' : '该候选的采样概率', trace.next_token.sampled_prob);
    }
  }
  signal.throwIfAborted();
  return plan;
}
