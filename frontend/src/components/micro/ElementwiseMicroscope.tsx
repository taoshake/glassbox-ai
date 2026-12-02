import type { ElementwiseResult } from '../../types/api';
import { fieldText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function ElementwiseMicroscope({ result }: { result: ElementwiseResult }) {
  return <dl className={styles.metrics}>
    <div><dt>第一个输入值</dt><dd>{fieldText(result, 'lhs_value')}</dd></div>
    {(result.rhs_value !== null || result.rhs_value_special) &&
      <div><dt>第二个输入值</dt><dd>{fieldText(result, 'rhs_value')}</dd></div>}
    {(result.scalar_const !== null || result.scalar_const_special) &&
      <div><dt>运算使用的常数</dt><dd>{fieldText(result, 'scalar_const')}</dd></div>}
    <div><dt>逐元运算结果</dt><dd>{fieldText(result, 'output_value')}</dd></div>
  </dl>;
}
