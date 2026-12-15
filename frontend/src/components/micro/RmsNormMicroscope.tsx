import type { RMSNormResult } from '../../types/api';
import { fieldText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function RmsNormMicroscope({ result, opType }: { result: RMSNormResult; opType: string }) {
  const field = (key: keyof RMSNormResult & string) => fieldText(result, key);
  const steps = [
    ['rmsnorm.pow2', '分量平方', `(${field('x_val')})² ≈ ${field('x_sq')}`],
    ['rmsnorm.mean', '整行平方求均值', `mean(x²) = ${field('mean_sq')}`],
    ['rmsnorm.rsqrt', '加上小量，再开方取倒数', `1 / √(${field('mean_sq')} + ${field('eps')}) ≈ ${field('rsqrt')}`],
    ['rmsnorm.normalize', '各分量乘同一个倒数', `${field('x_val')} × ${field('rsqrt')} ≈ ${field('x_norm')}`],
    ['rmsnorm.scale', '乘这个分量的权重', `${field('x_norm')} × ${field('gamma')} ≈ ${field('y_val')}`],
  ];
  const active = opType === 'attn.q_norm' || opType === 'attn.k_norm' ? 'rmsnorm.scale' : opType;
  return <>
    <p>第 {result.token_idx + 1} 个词元的整行共用一个缩放系数。下面用分量 {result.dim_idx} 演示，最后一步再乘各自的权重。</p>
    <div className={styles.cards}>{steps.map(([id, name, equation], idx) => <div key={id} aria-current={active === id ? 'step' : undefined}>
      <h4>{idx + 1}. {name}{active === id && <small> · 当前输出</small>}</h4><code>{equation}</code>
    </div>)}</div>
    <h3>平方贡献最大的维度</h3>
    <div className={styles.contributors}>{result.all_x_sq_top_contributors.map(item =>
      <code key={item.dim_idx}>x[{item.dim_idx}]² = {fieldText(item, 'x_sq')}</code>)}</div>
  </>;
}
