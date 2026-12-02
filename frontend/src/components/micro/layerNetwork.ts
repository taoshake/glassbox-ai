import type { OpRecord, TensorRef, TraceSummary } from '../../types/api';
import type { InferenceGroup } from './inferenceGraph';

export type LayerPoint = 'input' | 'head' | 'mixed' | 'feed' | 'output';

export interface VectorCheckpoint {
  id: LayerPoint;
  label: string;
  description: string;
  tensor: TensorRef;
  operation: OpRecord;
  groupId: string;
  groupLabel: string;
}

export interface LayerVectors {
  layerIndex: number;
  checkpoints: VectorCheckpoint[];
  attention: TensorRef;
  heads: number;
  expertOps: OpRecord[];
}

/** Extract whole-token checkpoints, including the two distinct residual inputs.
 * Missing metadata falls back to the existing operation graph. */
export function layerVectors(group: InferenceGroup, trace: Pick<TraceSummary, 'tokens' | 'tensors'>): LayerVectors | undefined {
  const layer = group.ops[0]?.layer_idx;
  if (layer == null || group.id !== 'layer:' + layer || !trace.tokens.length) return;
  const op = (type: string) => group.ops.find(item => item.op_type === type);
  const first = op('residual.add_attn'), second = op('residual.add_mlp');
  const pv = op('attn.pv_matmul'), softmax = op('attn.softmax_prob');
  const feed = op('moe.weighted_combine') ?? op('ffn.down_proj');
  if (!first || !second || !pv || !softmax || !feed) return;
  const probability = trace.tensors[softmax.outputs[0]?.tensor_id];
  const count = trace.tokens.length;
  if (probability?.shape.length !== 3 || probability.axis_names.join() !== 'head,query_token,key_token' ||
      probability.shape[1] !== count || probability.shape[2] !== count || !probability.shape[0]) return;

  const entry = group.ops.find(item => item.block === 'input_layernorm');
  const residualInput = first.inputs.find(slot => slot.slot === 'lhs');
  if (!entry || !residualInput) return;
  const isMoe = feed.op_type === 'moe.weighted_combine';
  const source: [LayerPoint, string, string, OpRecord, string | undefined][] = [
    ['input', '层输入', '进入本层的向量；注意力从各位置的向量提取信息。', entry, residualInput.tensor_id],
    ['head', '注意力头', '这个头按注意力权重，把当前位置和前文的信息汇成一条向量。', pv, pv.outputs[0]?.tensor_id],
    ['mixed', '加回输入', '合并各个头、投影回隐藏维度，再加上同一位置的层输入。', first, first.outputs[0]?.tensor_id],
    ['feed', isMoe ? '专家汇总' : '前馈更新', isMoe
      ? '路由器为这个位置挑选专家，再将各专家的输出加权合并。'
      : '前馈网络单独加工这个位置的向量，算出要加回的更新。', feed, feed.outputs[0]?.tensor_id],
    ['output', '层输出', '把前馈更新加回注意力后的向量，送往下一步。', second, second.outputs[0]?.tensor_id],
  ];
  const checkpoints: VectorCheckpoint[] = [];
  for (const [id, label, description, operation, tid] of source) {
    const tensor = tid && trace.tensors[tid];
    const head = id === 'head';
    const parent = group.children.find(child => child.ops.includes(operation));
    if (!parent || !tensor || tensor.shape.length !== (head ? 3 : 2) || tensor.shape.at(-2) !== count ||
        tensor.axis_names.at(-2) !== 'token' || (head && (tensor.shape[0] !== probability.shape[0] || tensor.axis_names[0] !== 'head'))) return;
    checkpoints.push({id, label, description, tensor, operation, groupId: parent.id, groupLabel: parent.label});
  }
  return {layerIndex: layer, checkpoints, attention: probability, heads: probability.shape[0],
    expertOps: group.ops.filter(item => item.op_type === 'moe.expert.down_proj')};
}

export function expertsAt(network: LayerVectors, tokenIndex: number) {
  return network.expertOps.flatMap(op => {
    const {routed_tokens: tokens, expert_idx: index} = op.attributes;
    return Array.isArray(tokens) && tokens.includes(tokenIndex) && typeof index === 'number' ? [index] : [];
  });
}
