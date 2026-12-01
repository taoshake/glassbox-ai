import type { AdamWCellResult, AdamWParamSummary } from '../../types/extended';
import { exactScalar } from '../common/ScalarFormat';

export const adamwMatrices = [
  { field: 'w_old_tensor_id', label: '旧权重 W_old' },
  { field: 'grad_tensor_id', label: '裁剪后梯度 g' },
  { field: 'm_tensor_id', label: '一阶动量 m' },
  { field: 'v_tensor_id', label: '二阶动量 v' },
  { field: 'delta_w_tensor_id', label: '真实步长 ΔW' },
  { field: 'w_new_tensor_id', label: '新权重 W_new' },
] as const satisfies readonly { field: keyof AdamWParamSummary; label: string }[];

const cellTerms = [
  ['w_old', '旧权重 W_old'], ['grad', '裁剪后梯度 g'],
  ['m', '一阶动量 m'], ['v', '二阶动量 v'],
  ['m_hat', '偏置校正 m̂'], ['v_hat', '偏置校正 v̂'],
  ['weight_decay_term', '权重衰减项'], ['adam_step_term', '自适应步长项'],
  ['delta_w', '真实步长 ΔW'], ['w_new', '新权重 W_new'],
] as const;

export function formatAdamWTerms(cell: AdamWCellResult) {
  return cellTerms.map(([field, label]) => ({ field, label, value: exactScalar(cell[field]) }));
}
