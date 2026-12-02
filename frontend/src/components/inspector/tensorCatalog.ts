import type { OpRecord, ParameterInfo, TensorRef, TraceSummary } from '../../types/api';

const blocks: Record<string, string> = {
  embedding: '词嵌入', input_layernorm: '输入归一化', self_attn: '自注意力',
  residual_1: '注意力残差', post_attention_layernorm: '前馈前归一化', mlp: '前馈网络',
  mlp_moe: '混合专家网络', residual_2: '前馈残差', final_norm: '最终归一化',
  lm_head: '词表打分', sampling: '采样',
};
const slots: Record<string, string> = {
  out: '输出', ids: '词元编号', x: '输入向量', q: '查询向量', k: '键向量', v: '值向量',
  cos: '位置余弦', sin: '位置正弦', indices: '专家编号', weights: '专家权重',
  lhs: '左侧向量', rhs: '右侧向量', scores: '分数', probs: '概率', exp: '指数项',
};
const roleNames: Record<TensorRef['role'], string> = {
  input: '输入张量', activation: '运算结果', parameter: '模型权重', buffer: '中间量',
  mask: '掩码', logits: '词表分数', probs: '概率', gradient: '梯度',
};
export interface TensorEntry {
  id: string; name: string; fullName: string; technical: string; shape: number[];
  section: string; group: string; param?: string; op?: string;
}
type Binding = { op: OpRecord; name: string; param?: string };

export function tensorName(ref: TensorRef, entries: ReadonlyMap<string, TensorEntry>) {
  const known = entries.get(ref.tensor_id);
  if (known) return known.fullName;
  // The binary diff endpoint records the two operand IDs as B − A.
  const [after, before] = ref.name.split(' − ');
  if (before) {
    const a = entries.get(before), b = entries.get(after);
    return a && b ? `差值（${b.fullName} 减去 ${a.fullName}）` : '张量差值';
  }
  return roleNames[ref.role];
}

export function traceEntries(trace: Pick<TraceSummary,'ops'|'tensors'> | null): TensorEntry[] {
  if (!trace) return [];
  const bindings = new Map<string, Binding>();
  for (const op of trace.ops) {
    const label = op.display_name.split(/\s*[（(]/)[0];
    const prefix = Number.isInteger(op.attributes.expert_idx) ? `专家 ${op.attributes.expert_idx} · ${label}` : label;
    for (const input of op.inputs) {
      if (!bindings.has(input.tensor_id)) bindings.set(input.tensor_id, { op,
        name: input.slot === 'ids' ? '输入词元编号' : `${prefix} · 输入（${slots[input.slot] ?? input.slot}）` });
    }
    for (const output of op.outputs) bindings.set(output.tensor_id, { op,
      name: `${prefix} · ${slots[output.slot] ?? '输出（' + output.slot + '）'}` });
    for (const param of op.params) if (!bindings.has(param.tensor_id)) {
      bindings.set(param.tensor_id, { op, param: param.param_name, name: `${prefix} · 本次使用的权重` });
    }
    if (op.delta.delta_tensor_id) bindings.set(op.delta.delta_tensor_id, { op, name: `${prefix} · 前后差值` });
  }
  return Object.values(trace.tensors).map(ref => {
    const binding = bindings.get(ref.tensor_id), op = binding?.op;
    const block = op ? blocks[op.block] ?? op.block : '其他张量';
    const section = op?.layer_idx != null ? `第 ${op.layer_idx + 1} 层` : block;
    const group = op?.layer_idx != null ? block : '';
    const name = binding?.name ?? roleNames[ref.role];
    const fullName = [section, group && !name.startsWith(group) ? group : '', name].filter(Boolean).join(' · ');
    return { id: ref.tensor_id, name, fullName, technical: [ref.name, ref.tensor_id].join('\n'),
      shape: ref.shape, section, group, param: binding?.param, op: op?.op_id };
  });
}

export function paramEntry(param: ParameterInfo): TensorEntry {
  const section = param.layer_idx === null ? '全局参数' : `第 ${param.layer_idx + 1} 层`;
  return { id: param.tensor_id, name: param.param_name, fullName: section + ' · ' + param.param_name,
    technical: param.tensor_id, param: param.param_name, shape: param.shape, section, group: param.module_group };
}
