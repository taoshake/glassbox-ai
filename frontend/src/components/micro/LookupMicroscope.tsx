import { useAppStore } from '../../store/useAppStore';
import type { LookupResult, OpRecord } from '../../types/api';
import { fieldText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function LookupMicroscope({ result, op }: { result: LookupResult; op: OpRecord }) {
  const inspect = useAppStore(state => state.inspectTensor);
  const jump = useAppStore(state => state.jumpToWorkbench);
  const weight = op.params.find(param => param.slot === 'weight') ?? op.params[0];
  return <>
    <dl className={styles.metrics}>
      <div><dt>句中位置</dt><dd>第 {result.token_idx + 1} 个词元「{result.token_text}」</dd></div>
      <div><dt>词元编号 (Token ID)</dt><dd>{result.token_id}</dd></div>
      <div><dt>权重行 / 维度</dt><dd>[{result.weight_row_index}, {result.dim_idx}]</dd></div>
      <div className={styles.exactMetric}><dt>精确嵌入值</dt><dd>{fieldText(result, 'output_value')}</dd></div>
    </dl>
    <button disabled={!weight} onClick={() => {
      if (!weight) return;
      inspect(weight.tensor_id, [result.weight_row_index, result.dim_idx], weight.param_name);
      jump('tensor');
    }}>在张量显微镜查看嵌入行 {result.weight_row_index}</button>
  </>;
}
