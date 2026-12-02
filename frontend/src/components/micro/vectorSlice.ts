import type { OpRecord, TensorRef } from '../../types/api';
import { exactScalar } from '../common/ScalarFormat';

export const vectorPageSize = 16;
export type VectorCursor = Record<string, number>;

export function vectorValue(value: number, fullPrecision: boolean) {
  if (fullPrecision || !Number.isFinite(value) || value === 0) return exactScalar(value);
  return String(Number(value.toPrecision(6)));
}

const axisLabels: Record<string, string> = {
  token: '词元', query_token: '查询词元', key_token: '键词元', routed_token: '专家内的词元',
  head: '注意力头', kv_head: '键值头', hidden: '隐藏维度', head_dim: '头内维度',
  query_feature: '查询维度', key_feature: '键维度', value_feature: '值维度',
  attention_feature: '拼接维度', intermediate: '前馈维度', singleton: '标量',
  vocab: '词表编号', selected_expert: '入选序号', expert: '专家编号',
};
export const axisLabel = (name: string) => axisLabels[name] ?? name;

export function coordinateKey(name: string, op: OpRecord, slot: string) {
  if (name === 'query_token') return 'token';
  if (name === 'token' && ((op.op_type === 'attn.qk_matmul' && slot === 'k')
    || (op.op_type === 'attn.pv_matmul' && slot === 'v'))) return 'key_token';
  if (name === 'routed_token') return `routed_token:${op.attributes.expert_idx ?? slot}`;
  return name;
}

export function axisIndex(name: string, size: number, op: OpRecord, slot: string, cursor: VectorCursor, routed = op.attributes.routed_tokens) {
  let index = cursor[coordinateKey(name, op, slot)] ?? 0;
  if (name === 'routed_token' && Array.isArray(routed) && routed.includes(cursor.token)) index = routed.indexOf(cursor.token);
  return Math.max(0, Math.min(size - 1, index));
}

export function vectorWindow(tensor: TensorRef, op: OpRecord, slot: string, cursor: VectorCursor, routed = op.attributes.routed_tokens) {
  const extent = tensor.shape.at(-1) ?? 0;
  const axis = tensor.axis_names.at(-1) ?? '';
  const pageKey = 'page:' + coordinateKey(axis, op, slot);
  const offset = Math.max(0, Math.min(extent - 1, cursor[pageKey] ?? 0));
  const start = Math.floor(offset / vectorPageSize) * vectorPageSize;
  const end = Math.min(extent, start + vectorPageSize);
  const fixed = tensor.shape.slice(0, -1).map((size, i) => axisIndex(tensor.axis_names[i], size, op, slot, cursor, routed));
  return { fixed, start, end, extent, axis, pageKey };
}

export function checkpointCursor(cursor: VectorCursor, op: OpRecord, tokenIndex: number, dim?: number) {
  const next: VectorCursor = {...cursor, token: tokenIndex};
  const routed = op.attributes.routed_tokens;
  if (Array.isArray(routed) && routed.includes(tokenIndex)) {
    next[coordinateKey('routed_token', op, op.outputs[0]?.slot ?? 'out')] = routed.indexOf(tokenIndex);
  }
  if (dim !== undefined) next['page:hidden'] = dim;
  return next;
}

/** Project a selected output cell back onto the same head, token row and column in the matrix. */
export function outputCursor(tensor: TensorRef, op: OpRecord, slot: string, coord: number[]): VectorCursor {
  if (coord.length !== tensor.shape.length || coord.some((n,i) => !Number.isInteger(n) || n < 0 || n >= tensor.shape[i])) return {};
  const next: VectorCursor = {};
  tensor.axis_names.forEach((axis, i) => {
    const key = coordinateKey(axis, op, slot);
    if (i === coord.length - 1) next['page:' + key] = coord[i];
    else {
      next[key] = coord[i];
      const routed = op.attributes.routed_tokens;
      if (axis === 'routed_token' && Array.isArray(routed) && Number.isInteger(routed[coord[i]])) {
        next.token = routed[coord[i]];
      }
    }
  });
  return next;
}

// Shape alone also matches some projections between different coordinate spaces.
export function comparableVectorPair(op: OpRecord, input?: TensorRef, output?: TensorRef) {
  return !!input && !!output && op.delta.comparable
    && input.tensor_id === op.delta.input_tensor_id && output.tensor_id === op.delta.output_tensor_id
    && input.shape.length === output.shape.length
    && input.shape.every((n, i) => n === output.shape[i] && input.axis_names[i] === output.axis_names[i]);
}
