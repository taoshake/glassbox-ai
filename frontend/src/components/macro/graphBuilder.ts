import type { OpRecord, TensorRef, TraceSummary } from '../../types/api';

export type GraphLevel = 'macro' | 'block' | 'atomic';
export type LayerScope = number | 'all';

export interface ComputeNode {
  id: string;
  title: string;
  category: string;
  layer: number | null;
  ops: OpRecord[];
  /** The final operation supplies the displayed output of a collapsed module. */
  op: OpRecord;
  output: TensorRef | null;
  durationMs: number;
}

export interface ComputeEdge {
  id: string;
  source: string;
  target: string;
  tensorIds: string[];
  residual: boolean;
}

const modules: Record<string, [title: string, category: string]> = {
  embedding: ['词嵌入 (Embedding)', 'lookup'],
  input_layernorm: ['输入归一化 (Input RMSNorm)', 'rmsnorm'],
  self_attn: ['自注意力 (Self-Attention)', 'attention'],
  residual_1: ['注意力残差相加 (Residual Add)', 'residual'],
  post_attention_layernorm: ['注意力后归一化 (Post RMSNorm)', 'rmsnorm'],
  mlp: ['门控前馈网络 (SwiGLU MLP)', 'ffn'],
  mlp_moe: ['混合专家网络 (MoE)', 'moe_route'],
  residual_2: ['前馈残差相加 (Residual Add)', 'residual'],
  final_norm: ['最终归一化 (Final Norm)', 'rmsnorm'],
  lm_head: ['词表投影 (LM Head)', 'matmul'],
  sampling: ['词元采样 (Sampling)', 'sampling'],
};

function groupFor(op: OpRecord, level: GraphLevel, scope: LayerScope) {
  const layer = op.layer_idx;
  if (level === 'atomic' && (scope === 'all' || layer === scope)) {
    return { id: op.op_id, title: op.display_name, category: op.category };
  }
  if (layer !== null && level !== 'block') {
    return { id: `layer:${layer}`, title: `第 ${layer + 1} 层 (Transformer)`, category: 'transformer' };
  }
  const [title, category] = modules[op.block] ?? [op.display_name, op.category];
  const id = layer === null ? `stage:${op.block}` : `layer:${layer}:${op.block}`;
  return { id, title, category };
}

/** Contract edges are producer → consumer. A gathered/reshaped input may name its producer via source_tensor_id. */
export function buildComputeGraph(
  trace: Pick<TraceSummary, 'ops' | 'tensors'>,
  level: GraphLevel,
  expandedLayer: LayerScope = 'all',
): { nodes: ComputeNode[]; edges: ComputeEdge[] } {
  const groups = new Map<string, ComputeNode>();
  const groupByOp = new Map<string, ComputeNode>();
  const producerByTensor = new Map<string, ComputeNode>();
  const ordered = [...trace.ops].sort((a, b) => a.op_index - b.op_index);
  for (const op of ordered) {
    const key = groupFor(op, level, expandedLayer);
    let node = groups.get(key.id);
    if (!node) {
      node = { ...key, layer: op.layer_idx, ops: [], op, output: null, durationMs: 0 };
      groups.set(key.id, node);
    }
    node.ops.push(op);
    node.op = op;
    node.output = trace.tensors[op.outputs[0]?.tensor_id] ?? null;
    node.durationMs += op.duration_ms;
    groupByOp.set(op.op_id, node);
    for (const output of op.outputs) producerByTensor.set(output.tensor_id, node);
  }

  const connections = new Map<string, ComputeEdge>();
  for (const op of ordered) {
    const target = groupByOp.get(op.op_id)!;
    for (const input of op.inputs) {
      const id = producerByTensor.has(input.tensor_id) ? input.tensor_id : input.source_tensor_id;
      if (!id) continue;
      const source = producerByTensor.get(id);
      if (!source || source === target) continue;
      const edgeId = `${source.id}→${target.id}`;
      let edge = connections.get(edgeId);
      if (!edge) {
        edge = { id: edgeId, source: source.id, target: target.id, tensorIds: [], residual: false };
        connections.set(edgeId, edge);
      }
      if (!edge.tensorIds.includes(id)) edge.tensorIds.push(id);
      if (op.op_type.startsWith('residual.add_') && input.slot === 'lhs' && target.ops.length === 1) {
        edge.residual = true;
      }
    }
  }
  return { nodes: [...groups.values()], edges: [...connections.values()] };
}
