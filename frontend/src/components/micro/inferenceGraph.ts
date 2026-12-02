import {
  ArrowDownUp, Binary, Blend, Braces, Calculator, CircleDot, Combine, Dices, Focus,
  GitBranch, Grid2X2, Layers3, ListFilter, Network, Plus, ScanLine, SlidersHorizontal, Split, Table2, Waypoints,
} from 'lucide-react';
import type { LessonEdge, LessonNode } from '../common/LessonGraph';
import { buildComputeGraph } from '../macro/graphBuilder';
import type { OpRecord, Slot, TensorRef, TraceSummary } from '../../types/api';

type TraceData = Pick<TraceSummary, 'ops' | 'tensors'>;
type Caption = Pick<LessonNode, 'label' | 'detail' | 'icon' | 'tone'>;
export interface InferenceGroup extends LessonNode {
  ops: OpRecord[];
  children: InferenceGroup[];
}

const modules: Record<string, Caption> = {
  embedding: { label: '词嵌入', detail: '把词元编号换成向量', icon: Table2, tone: 'mint' },
  input_layernorm: { label: '输入归一化', detail: '调整向量的尺度', icon: SlidersHorizontal },
  self_attn: { label: '自注意力', detail: '从前文汇集信息', icon: Network, tone: 'blue' },
  residual_1: { label: '注意力残差相加', detail: '加回层的原始输入', icon: Plus, tone: 'amber' },
  post_attention_layernorm: { label: '前馈前归一化', detail: '调整残差流的尺度', icon: SlidersHorizontal },
  mlp: { label: '前馈网络', detail: '用门控选择特征', icon: GitBranch, tone: 'violet' },
  mlp_moe: { label: '混合专家网络', detail: '把各词元分给专家', icon: Split, tone: 'violet' },
  residual_2: { label: '前馈残差相加', detail: '加回前馈前的向量', icon: Plus, tone: 'amber' },
  final_norm: { label: '最终归一化', detail: '调整末层向量的尺度', icon: SlidersHorizontal },
  lm_head: { label: '词表投影', detail: '给词表中的每个词元打分', icon: Grid2X2, tone: 'violet' },
  sampling: { label: '词元采样', detail: '从概率中选下一个词元', icon: Dices, tone: 'amber' },
};

const attentionGroups = [
  { label: '查询向量 Q', detail: '这个词元要寻找什么', icon: Focus, tone: 'blue', kinds: ['q_proj', 'q_norm', 'rope_q'] },
  { label: '键向量 K', detail: '可被匹配的特征', icon: ScanLine, tone: 'blue', kinds: ['k_proj', 'k_norm', 'rope_k', 'gqa_repeat_k'] },
  { label: '值向量 V', detail: '各词元携带的信息', icon: Braces, tone: 'blue', kinds: ['v_proj', 'gqa_repeat_v'] },
  { label: '位置信息', detail: '旋转编码的正弦与余弦', icon: CircleDot, tone: 'violet', kinds: ['rope_freqs'] },
  { label: '计算注意力分数', detail: '比较查询和键，再遮住未来位置', icon: Calculator, tone: 'amber', kinds: ['qk_matmul', 'qk_scale', 'causal_mask'] },
  { label: '转为概率', detail: '分数归一化为注意力权重', icon: ListFilter, tone: 'amber', kinds: ['softmax_max', 'softmax_exp', 'softmax_prob'] },
  { label: '汇集信息', detail: '加权求和值向量，合并各头', icon: Combine, tone: 'mint', kinds: ['pv_matmul', 'concat_heads', 'o_proj'] },
] satisfies (Caption & { kinds: string[] })[];

function groupBy<T>(items: T[], key: (item: T) => string) {
  const result = new Map<string, T[]>();
  for (const item of items) {
    const id = key(item);
    const bucket = result.get(id);
    if (bucket) bucket.push(item);
    else result.set(id, [item]);
  }
  return result;
}

function shortName(label: string) {
  return label.split(/\s*[（(]/)[0] || label;
}

function leaf(op: OpRecord): InferenceGroup {
  return {id: op.op_id, label: shortName(op.display_name), detail: op.op_type,
    icon: Calculator, tone: 'blue', ops: [op], children: []};
}

function branch(id: string, caption: Caption, children: InferenceGroup[]): InferenceGroup {
  return {...caption, id, children, ops: children.flatMap(child => child.ops).sort((a, b) => a.op_index - b.op_index)};
}

function blockGroup(id: string, ops: OpRecord[]): InferenceGroup {
  const block = ops[0].block;
  const caption = modules[block] ?? {label: block, icon: Network};
  if (ops.length === 1) return {...leaf(ops[0]), ...caption};
  if (block === 'self_attn') {
    const part = (op: OpRecord) => attentionGroups.find(group => group.kinds.includes(op.op_type.slice(5)));
    const groups = groupBy(ops, op => part(op)?.label ?? op.op_id);
    return branch(id, caption, [...groups].map(([key, members]) => {
      const label = part(members[0]);
      if (members.length === 1) return {...leaf(members[0]), ...label};
      return branch(id + '/' + key, label!, members.map(leaf));
    }));
  }
  if (block === 'mlp_moe') {
    const groups = groupBy(ops, op => {
      if (op.op_type.startsWith('moe.expert.') && Number.isInteger(op.attributes.expert_idx)) return '专家 ' + op.attributes.expert_idx;
      if (['moe.router_logits','moe.router_softmax','moe.topk_select'].includes(op.op_type)) return '专家路由';
      return op.op_id;
    });
    return branch(id, caption, [...groups].map(([key, members]) => members.length === 1
      ? leaf(members[0]) : branch(id + '/' + key, {label: key, icon: GitBranch, tone: 'violet',
        detail: key === '专家路由' ? '计算分数并选出专家' : '处理分配到的词元'}, members.map(leaf))));
  }
  return branch(id, caption, ops.map(leaf));
}

export function buildInferenceTree(trace: TraceData) {
  const ordered = [...trace.ops].sort((a, b) => a.op_index - b.op_index);
  const stages = groupBy(ordered, op => op.layer_idx !== null ? 'layer:' + op.layer_idx
    : ['final_norm','lm_head'].includes(op.block) ? 'readout' : op.block);
  const rootNodes = [...stages].map(([id, ops]) => {
    const layer = ops[0].layer_idx;
    if (layer === null && id !== 'readout') return blockGroup(id, ops);
    const blocks = [...groupBy(ops, op => op.block)].map(([name, members]) => blockGroup(id + '/' + name, members));
    return layer !== null
      ? branch(id, {label: `第 ${layer + 1} 层`, detail: '注意力与前馈网络', icon: Layers3, tone: 'blue'}, blocks)
      : branch(id, {label: '词表打分', detail: '从隐藏向量得到分数', icon: Grid2X2, tone: 'violet'}, blocks);
  });
  const layers = rootNodes.filter(group => group.ops[0].layer_idx !== null);
  if (layers.length > 3) {
    rootNodes.splice(rootNodes.indexOf(layers[0]), layers.length, branch('layers', {
      label: 'Transformer 层', detail: `${layers.length} 层逐层处理向量`, icon: Layers3, tone: 'blue',
    }, layers));
  }
  const root = branch('root', {label: '推理全图', icon: Waypoints}, rootNodes);
  const paths = new Map<string, InferenceGroup[]>();
  function visit(node: InferenceGroup, ancestors: InferenceGroup[]) {
    const path = [...ancestors, node];
    paths.set(node.id, path);
    node.children.forEach(child => visit(child, path));
  }
  visit(root, []);
  const atomic = buildComputeGraph(trace, 'atomic');
  const produced = new Set(ordered.flatMap(op => op.outputs.map(slot => slot.tensor_id)));
  return { root, paths, atomic, produced, tensors: trace.tensors };
}

export type InferenceTree = ReturnType<typeof buildInferenceTree>;
export type GraphTarget = { kind: 'group'; id: string }
  | { kind: 'tensor'; tensor: TensorRef; label: string }
  | { kind: 'values'; slot: number };

const slotLabels: Record<string, string> = {
  ids: '词元编号', weight: '权重', out: '输出向量', q: '查询向量 Q', k: '键向量 K', v: '值向量 V',
  x: '输入向量', lhs: '左侧输入', rhs: '右侧输入', p: '注意力概率', scores: '分数',
  cos: '位置余弦', sin: '位置正弦', weights: '专家权重', indices: '专家编号',
};

const outputHints: Record<string, string> = {
  'rmsnorm.scale': '归一化缩放后的向量', 'attn.rope_q': '加入位置信息后的 Q', 'attn.rope_k': '加入位置信息后的 K',
  'attn.gqa_repeat_k': '复制到与 Q 相同头数的 K', 'attn.gqa_repeat_v': '复制到与 Q 相同头数的 V',
  embed_lookup: '从词表取出的词元向量', 'attn.softmax_prob': '分给各位置的注意力权重',
};

function shape(ref?: TensorRef, producer?: OpRecord) {
  if (!ref) return undefined;
  const hint = producer && outputHints[producer.op_type];
  return `${hint ? hint + ' · ' : ''}[${ref.shape.join(' × ')}]`;
}

/** Project the trace's real producer/consumer edges onto the visible children. */
export function inferenceDiagram(tree: InferenceTree, group: InferenceGroup, withPreviews = true) {
  const nodes: LessonNode[] = group.children.map(child => {
    if (!withPreviews || child.children.length > 12) return child;
    const next = inferenceDiagram(tree, child, false);
    if (next.nodes.length > 12) return child;
    return {...child, preview: {nodes: next.nodes.map(node => node.id), edges: next.edges}};
  });
  const edges: LessonEdge[] = [];
  const targets = new Map<string, GraphTarget>();
  const edgeKeys = new Set<string>();
  function connect(source: string, target: string, residual = false) {
    const key = source + '→' + target;
    if (source === target || edgeKeys.has(key)) return;
    edges.push({source, target, ...(residual && {kind: 'residual' as const})});
    edgeKeys.add(key);
  }
  function tensorNode(id: string, tensor: TensorRef, label: string, icon = Binary, producer?: OpRecord) {
    if (!targets.has(id)) {
      nodes.push({id, label, detail: shape(tensor, producer), icon, tone: 'mint', expandable: false});
      targets.set(id, {kind: 'tensor', tensor, label});
    }
  }
  if (!group.children.length) {
    const op = group.ops[0];
    const addInput = (slot: Slot, id: string, label: string, parameter = false) => {
      const ref = tree.tensors[slot.tensor_id];
      if (!ref) return;
      tensorNode(id, ref, label, parameter ? Table2 : Binary);
      connect(id, 'compute');
    };
    op.inputs.forEach((slot, i) => addInput(slot, 'in:' + i, slotLabels[slot.slot] ?? `输入 · ${slot.slot}`));
    op.params.forEach((slot, i) => addInput(slot, 'param:' + i, op.op_type === 'embed_lookup' ? '词嵌入表' : slotLabels[slot.slot] ?? slot.param_name, true));
    nodes.push({id: 'compute', label: shortName(op.display_name), detail: op.op_type, icon: Calculator, tone: 'blue', expandable: false});
    targets.set('compute', {kind: 'values', slot: 0});
    op.outputs.forEach((slot, i) => {
      const id = 'out:' + i;
      nodes.push({id, label: slot.slot === 'out' ? '运算结果' : slotLabels[slot.slot] ?? slot.slot,
        detail: shape(tree.tensors[slot.tensor_id], op), icon: Blend, tone: 'amber', expandable: false});
      targets.set(id, {kind: 'values', slot: i});
      connect('compute', id);
    });
    return {nodes, edges, targets};
  }

  const owner = new Map<string, string>();
  for (const child of group.children) {
    targets.set(child.id, {kind: 'group', id: child.id});
    child.ops.forEach(op => owner.set(op.op_id, child.id));
  }
  const includeBoundary = group !== tree.root && group.id !== 'layers';
  for (const edge of tree.atomic.edges) {
    const target = owner.get(edge.target);
    if (!target) continue;
    const source = owner.get(edge.source);
    if (source) connect(source, target, edge.residual);
    else if (includeBoundary) {
      for (const tid of edge.tensorIds) {
        const tensor = tree.tensors[tid];
        if (!tensor) continue;
        const producer = tree.paths.get(edge.source)?.at(-1)?.ops[0];
        const outputName = producer?.outputs.find(slot => slot.tensor_id === tid)?.slot;
        const label = /^layer:\d+$/.test(group.id) ? '层输入' :
          outputName && slotLabels[outputName] && outputName !== 'out' ? slotLabels[outputName] :
          producer ? shortName(producer.display_name) + '输出' : '上游输入';
        const id = 'tensor:' + tid;
        tensorNode(id, tensor, label, ArrowDownUp, producer);
        connect(id, target, edge.residual);
      }
    }
  }
  // Raw inputs such as token IDs have no producing operation in the trace.
  if (includeBoundary) for (const child of group.children) {
    for (const op of child.ops) for (const slot of op.inputs) {
      const tid = slot.source_tensor_id ?? slot.tensor_id;
      const tensor = tree.tensors[tid];
      if (tree.produced.has(tid) || !tensor) continue;
      tensorNode('tensor:' + tid, tensor, slotLabels[slot.slot] ?? '输入张量');
      connect('tensor:' + tid, child.id);
    }
  }
  return {nodes, edges, targets};
}
