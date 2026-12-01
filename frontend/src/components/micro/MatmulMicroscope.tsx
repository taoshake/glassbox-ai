import { useState } from 'react';
import type { EChartsOption } from 'echarts';
import type { MatmulResult } from '../../types/api';
import { StepperChart } from './StepperChart';
import { chartNumber, scalarText } from './provenanceFormat';
import styles from './Microscope.module.css';

export function MatmulMicroscope({ result }: { result: MatmulResult }) {
  const [showTerms, setShowTerms] = useState(false);
  const contributions = [...result.top_positive, ...result.top_negative];
  const bars: EChartsOption = {
    grid: { top: 20, bottom: 60, left: 12, right: 20, containLabel: true },
    tooltip: { trigger: 'axis', confine: true },
    xAxis: { type: 'category', data: contributions.map(item => 'k=' + item.k) },
    yAxis: { type: 'value' },
    dataZoom: contributions.length > 16 ? [{ type: 'slider', bottom: 5 }] : [],
    series: [{
      name: '乘积贡献', type: 'bar',
      data: contributions.map(item => ({
        value: chartNumber(item.product),
        itemStyle: { color: (item.product ?? 0) < 0 ? '#fa997f' : '#79e3c8' },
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
    <p>沿 k 将 <code>{result.a_label}</code> 与 <code>{result.b_label}</code> 对应分量相乘，再依次相加。</p>
    <div className={styles.plotPair}>
      <div><h3>正负贡献最大的维度</h3>{contributions.length
        ? <StepperChart option={bars} label="各维度的正负乘积贡献" />
        : <p>没有正负贡献项。</p>}</div>
      <div><h3>累计和 (Cumulative Sum)</h3><StepperChart option={line} label="沿收缩维度的逐项累计和" /></div>
    </div>
    <details onToggle={event => setShowTerms(event.currentTarget.open)}>
      <summary>完整逐项明细 · {result.k_len} 项</summary>
      {showTerms && <div className={styles.scroll}><table>
        <thead><tr>{['k', 'a[k]', 'b[k]', 'a[k] × b[k]', '累计和'].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
        <tbody>{result.products.map((value, k) => <tr key={k}>
          <th scope="row">{k}</th><td>{scalarText(result.a_values[k])}</td><td>{scalarText(result.b_values[k])}</td>
          <td>{scalarText(value)}</td><td>{scalarText(result.cumsum[k])}</td>
        </tr>)}</tbody>
      </table></div>}
    </details>
  </>;
}
