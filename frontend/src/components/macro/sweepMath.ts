import type { OpRecord, TensorRef, TraceSummary } from '../../types/api';

type SweepTrace = Pick<TraceSummary, 'ops' | 'tensors'>;

export interface SweepDescription {
  left: TensorRef;
  right: TensorRef;
  output: TensorRef;
  labels: [string, string, string];
  transposeRight: boolean;
  heads: number;
  m: number;
  k: number;
  n: number;
}

/** Use the recorded operand view (including routed tokens), whose axes can differ from its producer. */
export function describeSweep(trace: Pick<SweepTrace, 'tensors'>, op: OpRecord): SweepDescription | undefined {
  if (op.category !== 'matmul') return;
  const qk = op.op_type === 'attn.qk_matmul';
  const pv = op.op_type === 'attn.pv_matmul';
  const leftSlot = op.inputs.find(slot => slot.slot === (qk ? 'q' : pv ? 'p' : 'x'));
  const rightSlot = qk || pv
    ? op.inputs.find(slot => slot.slot === (qk ? 'k' : 'v'))
    : op.params.find(slot => slot.slot === 'weight');
  if (!leftSlot || !rightSlot || !op.outputs[0]) return;
  const left = trace.tensors[leftSlot.tensor_id];
  const right = trace.tensors[rightSlot.tensor_id];
  const output = trace.tensors[op.outputs[0].tensor_id];
  const rank = qk || pv ? 3 : 2;
  if (![left, right, output].every(tensor => tensor?.shape.length === rank && tensor.shape.every(d => Number.isInteger(d) && d > 0))) return;
  const heads = rank === 3 ? left.shape[0] : 1;
  if (rank === 3 && (right.shape[0] !== heads || output.shape[0] !== heads)) return;
  const [m, k] = left.shape.slice(-2);
  const [rightRows, rightCols] = right.shape.slice(-2);
  const n = pv ? rightCols : rightRows;
  if (k !== (pv ? rightRows : rightCols) || output.shape.at(-2) !== m || output.shape.at(-1) !== n) return;
  return {
    left, right, output, m, k, n, heads, transposeRight: !pv,
    labels: qk ? ['Q', 'Kᵀ', 'S'] : pv ? ['P', 'V', 'O'] : ['X', 'Wᵀ', 'Y'],
  };
}

export function pickSweepOp(trace: SweepTrace, selectedOpId: string | null): OpRecord | undefined {
  const selected = trace.ops.find(op => op.op_id === selectedOpId);
  if (selected && describeSweep(trace, selected)) return selected;
  return trace.ops.find(op => op.layer_idx === 0 && op.op_type === 'attn.q_proj' && describeSweep(trace, op))
    ?? trace.ops.find(op => describeSweep(trace, op));
}
