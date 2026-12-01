import type { RMSNormResult } from '../../types/api';
import { fieldText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function RmsNormMicroscope({ result }: { result: RMSNormResult }) {
  const field = (key: keyof RMSNormResult & string) => fieldText(result, key);
  const steps = [
    ['分量平方', `${field('x_val')}² = ${field('x_sq')}`],
    ['整行平方求均值', `mean(x²) = ${field('mean_sq')}`],
    ['均方根', `√(${field('mean_sq')} + ${field('eps')}) ≈ ${field('rms')}`],
    ['归一化', `xᵢ / rms ≈ ${field('x_val')} × ${field('rsqrt')} ≈ ${field('x_norm')}`],
    ['权重缩放', `${field('x_norm')} × ${field('gamma')} ≈ ${field('y_val')}`],
  ];
  return <>
    <div className={styles.cards}>{steps.map(([name, equation], idx) => <div key={name}>
      <h4>{idx + 1}. {name}</h4><code>{equation}</code>
    </div>)}</div>
    <h3>平方贡献最大的维度</h3>
    <div className={styles.contributors}>{result.all_x_sq_top_contributors.map(item =>
      <code key={item.dim_idx}>x[{item.dim_idx}]² = {fieldText(item, 'x_sq')}</code>)}</div>
  </>;
}
