import type { Token } from '../../types/api';
import type { BackwardOpRecord, PerTokenLoss } from '../../types/extended';

export function orderedBackwardOps(ops: readonly BackwardOpRecord[]) {
  return [...ops].sort((a, b) => a.op_index - b.op_index);
}

export function tokenLossRows(tokens: readonly Token[], losses: readonly PerTokenLoss[]) {
  // Position i predicts token i + 1. The API already pairs that target with its probability and NLL.
  return losses.map((loss, position) => ({
    ...loss,
    position,
    contextToken: tokens[position],
  }));
}
