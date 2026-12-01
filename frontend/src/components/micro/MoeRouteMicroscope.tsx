import type { MoERouteResult } from '../../types/api';
import { fieldText, scalarText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function MoeRouteMicroscope({ result }: { result: MoERouteResult }) {
  const selected = new Map(result.selected_experts.map((expert, slot) => [expert, slot]));
  const hasOutputs = result.expert_outputs_at_dim.length === result.selected_weights.length;
  const terms = result.selected_weights.map((weight, i) =>
    `(${scalarText(weight)} × ${scalarText(result.expert_outputs_at_dim[i])})`);
  return <>
    <h3>专家路由与 Top-{result.selected_experts.length} 选择</h3>
    <div className={styles.scroll}><table>
      <thead><tr>{['专家', '路由分数 (Logit)', '路由概率 (Softmax)', '入选权重', '专家输出分量'].map(title =>
        <th scope="col" key={title}>{title}</th>)}</tr></thead>
      <tbody>{result.expert_logits.map((logit, expert) => {
        const slot = selected.get(expert);
        return <tr key={expert} className={slot !== undefined ? styles.selected : undefined}>
          <th scope="row">{expert}</th><td>{scalarText(logit)}</td><td>{scalarText(result.expert_probs[expert])}</td>
          <td>{slot === undefined ? '未入选' : scalarText(result.selected_weights[slot])}</td>
          <td>{slot === undefined ? '—' : scalarText(result.expert_outputs_at_dim[slot])}</td>
        </tr>;
      })}</tbody>
    </table></div>
    <h3>维度 {result.dim_idx} 的专家加权和</h3>
    {hasOutputs ? <code className={styles.formula}>{terms.join(' + ')} ≈ {fieldText(result, 'combined_value')}</code>
      : <p>该维度没有对应的专家输出。</p>}
  </>;
}
