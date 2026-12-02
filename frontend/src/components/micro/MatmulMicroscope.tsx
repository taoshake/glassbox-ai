import { useState } from 'react';
import type { EChartsOption } from 'echarts';
import type { MatmulResult } from '../../types/api';
import { StepperChart } from './StepperChart';
import { chartNumber, scalarText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function MatmulMicroscope({ result }: { result: MatmulResult }) {
  const [showTerms, setShowTerms] = useState(false);
  const [showCharts, setShowCharts] = useState(false);
  const contributions = [...result.top_positive, ...result.top_negative];
  const bars: EChartsOption = {
    grid: { top: 20, bottom: 60, left: 12, right: 20, containLabel: true },
    tooltip: { trigger: 'axis', confine: true },
    xAxis: { type: 'category', data: contributions.map(item => '维度 ' + item.k) },
    yAxis: { type: 'value' },
    dataZoom: contributions.length > 16 ? [{ type: 'slider', bottom: 5 }] : [],
    series: [{
      name: '乘积贡献', type: 'bar',
      data: contributions.map(item => ({
        value: chartNumber(item.product),
        itemStyle: { color: (item.product ?? 0) < 0 ? '#bd6449' : '#6150bb' },
      })),
    }],
  };
  const line: EChartsOption = {
    grid: { top: 20, bottom: 60, left: 12, right: 20, containLabel: true },
    tooltip: { trigger: 'axis', confine: true },
    xAxis: { type: 'category', boundaryGap: false, data: result.cumsum.map((_, k) => String(k)) },
    yAxis: { type: 'value' },
    dataZoom: result.k_len > 32 ? [{ type: 'slider', bottom: 5 }] : [],
    series: [{ name: '累计和', type: 'line', showSymbol: result.k_len < 32, data: result.cumsum.map(chartNumber) }],
  };
  return <>
    <h3>先看第一对数字</h3>
    <p className={styles.firstPair}>{[result.a_values[0], result.b_values[0], result.products[0]].map((n, i) =>
      <span key={i}>{i === 1 ? ' × ' : i === 2 ? ' ≈ ' : ''}<code title={scalarText(n)}>{typeof n === 'number' ? Number(n.toPrecision(6)) : scalarText(n)}</code></span>)}</p>
    <p>每个维度从「{result.a_label}」和「{result.b_label}」各取一个数相乘。把各维度的乘积加起来，就是上方的输出。</p>
    <details onToggle={event => setShowCharts(event.currentTarget.open)}><summary>查看各项贡献与累加曲线</summary>
    {showCharts && <div className={styles.plotPair}>
      <div><h3>正负贡献最大的维度</h3>{contributions.length
        ? <StepperChart option={bars} label="各维度的正负乘积贡献" />
        : <p>没有正负贡献项。</p>}</div>
      <div><h3>逐项累加的结果</h3><StepperChart option={line} label="各对数字乘积的逐项累计和" /></div>
    </div>}</details>
    <details onToggle={event => setShowTerms(event.currentTarget.open)}>
      <summary>完整逐项明细 · {result.k_len} 项</summary>
      {showTerms && <div className={styles.scroll}><table>
        <thead><tr>{['维度', '第一个数', '第二个数', '两数相乘', '加到这里的和'].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
        <tbody>{result.products.map((value, k) => <tr key={k}>
          <th scope="row">{k}</th><td>{scalarText(result.a_values[k])}</td><td>{scalarText(result.b_values[k])}</td>
          <td>{scalarText(value)}</td><td>{scalarText(result.cumsum[k])}</td>
        </tr>)}</tbody>
      </table></div>}
    </details>
  </>;
}
