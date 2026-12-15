import type { EChartsOption } from 'echarts';
import type { SoftmaxResult, TraceSummary } from '../../types/api';
import { StepperChart } from './StepperChart';
import { chartNumber, fieldText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function SoftmaxMicroscope({ result, opType, tokens }: { result: SoftmaxResult; opType: string; tokens?: TraceSummary['tokens'] }) {
  const field = (key: keyof SoftmaxResult & string) => fieldText(result, key);
  const entries = result.row_top_entries;
  const attention = opType === 'attn.softmax_prob';
  const unit = attention ? '词元位置' : opType === 'moe.router_softmax' ? '专家编号' : '词元编号';
  const label = (i: number) => attention ? `${i + 1} · ${tokens?.[i]?.display ?? '词元'}` : String(i);
  const option: EChartsOption = {
    legend: { data: ['原始分数', '概率'] },
    tooltip: { trigger: 'axis', confine: true },
    grid: { top: 55, bottom: 25, left: 10, right: 10, containLabel: true },
    xAxis: { type: 'category', data: entries.map(entry => label(entry.col_idx)) },
    yAxis: [{ type: 'value', name: '原始分数' }, { type: 'value', name: '概率', min: 0, max: 1 }],
    series: [
      { name: '原始分数', type: 'bar', data: entries.map(entry => chartNumber(entry.score)), itemStyle: { color: '#4878aa' } },
      { name: '概率', type: 'bar', yAxisIndex: 1, data: entries.map(entry => chartNumber(entry.prob)), itemStyle: { color: '#a45686' } },
    ],
  };
  return <>
    <div className={styles.cards}>
      <div><h4>原始分数</h4><code>s = {field('raw_score')}</code></div>
      <div><h4>减去行最大值</h4><code>{field('raw_score')} − ({field('row_max')}) = {field('shifted')}</code></div>
      <div><h4>指数变换</h4><code>exp({field('shifted')}) = {field('exp_val')}</code></div>
      <div><h4>除以全行指数和</h4><code>{field('exp_val')} / {field('sum_exp')} = {field('prob')}</code></div>
    </div>
    <h3>{attention ? '分给各位置的注意力' : '行内候选概率'} · 按概率显示前 {entries.length} 项</h3>
    <StepperChart option={option} label="候选分数与概率双轴柱状图" />
    <details><summary>查看候选精确数值</summary><div className={styles.scroll}><table>
      <thead><tr><th>{unit}</th><th>原始分数</th><th>概率</th></tr></thead>
      <tbody>{entries.map(entry => <tr key={entry.col_idx} className={entry.col_idx === result.col_idx ? styles.selected : undefined}><th scope="row">{label(entry.col_idx)}</th>
        <td>{fieldText(entry, 'score')}</td><td>{fieldText(entry, 'prob')}</td></tr>)}</tbody>
    </table></div></details>
  </>;
}
