import { api, fetchTensorSlice } from '../../../api/client';
import type { OpRecord, TensorRef } from '../../../types/api';
import { axisIndex, coordinateKey, type VectorCursor } from '../vectorSlice';
import type { ReplayContext, ReplayFrame, ReplayPlan, ReplayPlane, ReplayPlaneSpec } from './replayTypes';

/** Preserve the sublayer and expert when the same operator type occurs repeatedly. */
export function replayPeers(ops: OpRecord[], current: OpRecord) {
  if (current.layer_idx === null) return [];
  return ops.filter(item => item.layer_idx !== null && item.op_type === current.op_type &&
    item.block === current.block && item.attributes.expert_idx === current.attributes.expert_idx);
}

export function replayCoord(ref: TensorRef, op: OpRecord, slot: string, cursor: VectorCursor) {
  return ref.axis_names.map((axis, i) => {
    const key = coordinateKey(axis, op, slot);
    if (i === ref.shape.length - 1) {
      const value = cursor['page:' + key] ?? cursor[key] ?? 0;
      return Math.min(ref.shape[i] - 1, Math.max(0, value));
    }
    return axisIndex(axis, ref.shape[i], op, slot, cursor);
  });
}

export function genericReplayPlan(ctx: ReplayContext): ReplayPlan {
  const {trace, op, coord, cursor, slot} = ctx;
  const planes: ReplayPlaneSpec[] = [];
  const add = (role: ReplayPlaneSpec['role'], binding: OpRecord['outputs'][number], label: string) => {
    const ref = trace.tensors[binding.tensor_id];
    if (!ref) throw new Error('本次记录缺少张量元数据：' + label);
    planes.push({key: role + ':' + binding.slot, role, slot: binding.slot, title: label, ref,
      coord: role === 'output' ? coord : replayCoord(ref, op, binding.slot, cursor), mark: 'cell'});
  };
  op.inputs.forEach(binding => add('input', binding, '输入 · ' + binding.slot));
  op.params.forEach(binding => add('parameter', binding, '权重 · ' + binding.slot));
  add('output', op.outputs[slot], '输出 · ' + op.outputs[slot].slot);
  return {family: 'generic', title: op.display_name, explanation: op.zh_explain, planes};
}

export function replayPlaneCoord(plane: ReplayPlane, instance: number): number[] {
  if (!Number.isInteger(instance) || instance < 0 || instance >= plane.rows.length * plane.cols.length)
    throw new Error('选择的格子超出了当前窗口。');
  const col = plane.cols[instance % plane.cols.length];
  if (!plane.ref.shape.length) return [];
  if (plane.ref.shape.length === 1) return [col];
  return [...plane.coord.slice(0,-2), plane.rows[Math.floor(instance / plane.cols.length)], col];
}

function windowAt(size: number, center: number, limit: number) {
  const start = Math.floor(center / limit) * limit;
  return Array.from({length: Math.min(limit, size - start)}, (_, i) => start + i);
}

export function replayAxisText(ctx: ReplayContext, ref: TensorRef, axis: string, index: number) {
  if (['token','query_token','key_token'].includes(axis)) {
    return `${index + 1}·${ctx.trace.tokens[index]?.display ?? '词元'}`;
  }
  if (axis === 'routed_token') {
    const owner = ctx.op.attributes.routed_tokens ? ctx.op :
      ctx.trace.ops.find(op => op.outputs.some(b => b.tensor_id === ref.tensor_id));
    const routed = owner?.attributes.routed_tokens;
    if (Array.isArray(routed) && Number.isInteger(routed[index])) {
      const pos = routed[index] as number;
      return `${pos + 1}·${ctx.trace.tokens[pos]?.display ?? '词元'}`;
    }
  }
  if (axis === 'vocab') {
    const token = ctx.trace.tokens.find(t => t.id === index) ?? ctx.trace.next_token.top_candidates.find(t => t.id === index)
      ?? (ctx.trace.next_token.id === index ? ctx.trace.next_token : undefined);
    return token ? `${index}·${token.display}` : String(index);
  }
  return String(index);
}

export async function readReplayPlane(spec: ReplayPlaneSpec, ctx: ReplayContext, signal: AbortSignal): Promise<ReplayPlane> {
  signal.throwIfAborted();
  const {ref, coord} = spec;
  if (coord.length !== ref.shape.length || coord.some((n,i) => !Number.isInteger(n) || n < 0 || n >= ref.shape[i]))
    throw new Error('记录中的张量坐标超出范围：' + spec.title);
  const vector = ref.shape.length < 2;
  const rows = windowAt(vector ? 1 : ref.shape.at(-2)!, vector ? 0 : coord.at(-2)!, spec.rowLimit ?? 12);
  const cols = windowAt(ref.shape.at(-1) ?? 1, coord.at(-1) ?? 0, spec.colLimit ?? 16);
  let values: Float32Array;
  if (ref.shape.length) {
    const slice = await fetchTensorSlice(ref.tensor_id, {fixed_axes: coord.slice(0,-2),
      ...(vector ? {} : {row_start: rows[0], row_end: rows.at(-1)! + 1}),
      col_start: cols[0], col_end: cols.at(-1)! + 1});
    if (slice.sliceShape.join() !== (vector ? [cols.length] : [rows.length,cols.length]).join() ||
        slice.offsets.join() !== (vector ? [cols[0]] : [rows[0],cols[0]]).join()) throw new Error('切片形状或原始偏移与请求不符。');
    values = slice.data;
  } else {
    const stats = ref.stats;
    if (stats?.numel !== 1) throw new Error('这次记录没有标量读数。');
    const n = stats.neg_inf_count ? -Infinity : stats.pos_inf_count ? Infinity : stats.nan_count ? NaN : stats.min;
    if (n === null) throw new Error('标量的数值未记录。');
    values = Float32Array.of(n);
  }
  signal.throwIfAborted();
  return {...spec, rows, cols, values,
    rowLabels: rows.map(i => vector ? '向量' : replayAxisText(ctx, ref, ref.axis_names.at(-2)!, i)),
    colLabels: cols.map(i => replayAxisText(ctx, ref, ref.axis_names.at(-1) ?? 'singleton', i))};
}

type Planner = (ctx: ReplayContext, provenance: ReplayFrame['provenance'], signal: AbortSignal) => ReplayPlan | Promise<ReplayPlan>;

export async function loadReplayFrame(ctx: ReplayContext, signal: AbortSignal, planFor: Planner = genericReplayPlan): Promise<ReplayFrame> {
  signal.throwIfAborted();
  const binding = ctx.op.outputs[ctx.slot];
  const provenance = ctx.op.supports_provenance ? await api.provenance(ctx.trace.trace_id, ctx.op.op_id,
    {output_coord: ctx.coord, output_slot: binding.slot, top_k_contributors: 32}) : undefined;
  const actual = provenance ? {value: provenance.output_value, special: provenance.special} :
    await api.value(binding.tensor_id, ctx.coord);
  signal.throwIfAborted();
  const plan = await planFor(ctx, provenance, signal);
  signal.throwIfAborted();
  const planes = await Promise.all(plan.planes.map(p => readReplayPlane(p, ctx, signal)));
  signal.throwIfAborted();
  return {plan, planes, actual, provenance};
}
