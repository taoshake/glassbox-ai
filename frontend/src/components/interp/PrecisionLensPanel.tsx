import { ExperimentPlan } from './ExperimentPlan';
import { useMemo, useState, type FormEvent } from 'react';
import type { EChartsOption } from 'echarts';
import { extendedApi } from '../../api/extended';
import { KatexFormula } from '../common/KatexFormula';
import type { LogitLensCandidate, PrecisionCompareResult, PrecisionModeResult } from '../../types/extended';
import { formatPrecisionError, probabilityShift } from './precision';
import { ChangedSettings, formatPercent, InterpChart, styles, useExperiment, type PanelProps } from './shared';

const modes = ['fp16', 'bf16', 'int8'] as const;
const layerMetrics = {
  l2_error: 'L2 误差',
  max_abs_error: '最大绝对误差',
  snr_db: '信噪比 (dB)',
};
type LayerMetric = keyof typeof layerMetrics;

function PrecisionCard({ mode, measurement }: { mode: string; measurement: PrecisionModeResult }) {
  const { logits, kl_divergence, top1_match } = measurement;
  const readings = [
    ['KL 散度', formatPrecisionError(kl_divergence)],
    ['最终 Logits L2 误差', formatPrecisionError(logits.l2_error)],
    ['余弦相似度', formatPrecisionError(logits.cosine_similarity)],
    ['信噪比 SNR (dB)', formatPrecisionError(logits.snr_db, logits.snr_special)],
  ];
  return <article className={styles.metric}>
    <h4>{mode.toUpperCase()} <span className="badge">{top1_match ? 'Top-1 一致' : 'Top-1 改变'}</span></h4>
    <dl>{readings.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
  </article>;
}

function LayerCurves({ result }: { result: PrecisionCompareResult }) {
  const [metric, setMetric] = useState<LayerMetric>('l2_error');
  const option = useMemo<EChartsOption>(() => {
    const entries = Object.entries(result.results);
    const layers = [...new Set(entries.flatMap(([, measurement]) => measurement.layers.map(layer => layer.layer_idx)))].sort((a, b) => a - b);
    return {
      tooltip: { trigger: 'axis', confine: true },
      legend: { top: 0 },
      grid: { left: 8, right: 18, top: 40, bottom: 12, containLabel: true },
      xAxis: { type: 'category', data: layers.map(index => `第 ${index + 1} 层`), boundaryGap: false },
      yAxis: { type: 'value', scale: metric === 'snr_db' },
      series: entries.map(([mode, measurement]) => {
        const readings = new Map(measurement.layers.map(layer => [layer.layer_idx, layer[metric]]));
        return {
          name: mode.toUpperCase(), type: 'line', symbolSize: 6,
          data: layers.map(index => readings.get(index) ?? '-'),
        };
      }),
    };
  }, [result, metric]);
  const specialReadings = metric === 'snr_db' ? Object.entries(result.results).flatMap(([mode, measurement]) =>
    measurement.layers.filter(layer => layer.snr_db === null).map(layer =>
      mode.toUpperCase() + ` · 第 ${layer.layer_idx + 1} 层 ` + formatPrecisionError(layer.snr_db, layer.snr_special)),
  ) : [];
  return <section className={styles.section}>
    <div className={styles.sectionHead}>
      <h3>逐层误差曲线 <small>Layer Error</small></h3>
      <label className={styles.toolbar}>显示指标 <select value={metric} onChange={event => setMetric(event.target.value as LayerMetric)}>
        {Object.entries(layerMetrics).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
      </select></label>
    </div>
    <p>每个测量点比较同一层输出的残差流与 FP32 基线。</p>
    <InterpChart label={'各精度逐层' + layerMetrics[metric]} option={option} />
    {specialReadings.length > 0 && <p>特殊读数（曲线留空）　{specialReadings.join('，')}</p>}
  </section>;
}

function PredictionCell({ candidate, baseline }: { candidate?: LogitLensCandidate; baseline?: LogitLensCandidate[] }) {
  if (!candidate) return <td>—</td>;
  const shift = baseline && probabilityShift(candidate, baseline);
  return <td>
    <div><code>{candidate.display}</code> <small>#{candidate.id}</small></div>
    <span title={String(candidate.prob)}>{formatPercent(candidate.prob, 6)}</span>
    {shift !== undefined && <div><small>{shift === null ? 'FP32 前十以外' :
      'Δ ' + (shift > 0 ? '+' : '') + formatPrecisionError(shift * 100) + ' 个百分点'}</small></div>}
  </td>;
}

function PredictionTable({ result }: { result: PrecisionCompareResult }) {
  const entries = Object.entries(result.results);
  const ranks = Math.max(result.baseline_top10.length, ...entries.map(([, measurement]) => measurement.top10.length));
  return <section className={styles.section}>
    <h3>候选词排名与概率 <small>Top-10</small></h3>
    <p>各列按概率降序排列。Δ 按词元 ID 与 FP32 的同一候选词比较。</p>
    <div className={styles.scroll}><table className={styles.table} aria-label="末位置各精度的前十个预测词元">
      <thead><tr><th scope="col">排名</th><th scope="col">{result.baseline.toUpperCase()} 基线</th>
        {entries.map(([mode]) => <th scope="col" key={mode}>{mode.toUpperCase()}</th>)}
      </tr></thead>
      <tbody>{Array.from({ length: ranks }, (_, index) => <tr key={index}>
        <th scope="row">{index + 1}</th>
        <PredictionCell candidate={result.baseline_top10[index]} />
        {entries.map(([mode, measurement]) => <PredictionCell key={mode} candidate={measurement.top10[index]} baseline={result.baseline_top10} />)}
      </tr>)}</tbody>
    </table></div>
  </section>;
}

export function PrecisionLensPanel({ modelId, promptText, addBos }: PanelProps) {
  const [text, setText] = useState(promptText);
  const [precisions, setPrecisions] = useState<readonly (typeof modes[number])[]>(modes);
  const { result, busy, error, run, changed } = useExperiment<PrecisionCompareResult>([text,precisions]);
  function submit(event: FormEvent) {
    event.preventDefault();
    if (busy || !text.length || !precisions.length) return;
    void run(() => extendedApi.precisionCompare({ model_id: modelId, text, add_bos: addBos, precisions: [...precisions] }));
  }
  return <>
    <form className={styles.controls} onSubmit={submit}>
      <label className={styles.field}>提示词<input required value={text} onChange={event => setText(event.target.value)} /></label>
      <div className={styles.field}><span id="interp-precision-modes">对比精度</span>
        <div className={styles.toolbar} role="group" aria-labelledby="interp-precision-modes">
          {modes.map(mode => <label key={mode} className={styles.check}>
            <input type="checkbox" checked={precisions.includes(mode)} onChange={event => {
              const checked = event.target.checked;
              setPrecisions(selected => modes.filter(item => item === mode ? checked : selected.includes(item)));
            }} />{mode.toUpperCase()}
          </label>)}
        </div>
      </div>
      <button className={styles.run} type="submit" disabled={busy || !text.length || !precisions.length}>运行多精度对比</button>
    </form>
    {busy && <p role="status">正在计算 FP32 基线与所选精度的逐层误差…</p>}
    {error && <p className={styles.error} role="alert">{error}</p>}
    {!busy && !precisions.length && <p className={styles.empty}>至少勾选一种精度，才能与 FP32 对比。</p>}
    {!busy && changed && precisions.length>0 && <ChangedSettings/>}
    {!busy && !result && !error && !changed && precisions.length>0 && <ExperimentPlan kind="precision"/>}
    {result && <>
      <section className={styles.section}>
        <h3>精度总览 <small>{result.baseline.toUpperCase()} 基线</small></h3>
        <p>Top-1 表示末位置首选的词元，KL 散度越小，整个末位置分布越接近 FP32。其余指标对比所有位置的候选分数。</p>
        <details className={styles.formulas}>
          <summary>误差、相似度和信噪比怎么算？</summary>
          <KatexFormula latex={String.raw`e=x-y,\quad \lVert e\rVert_2=\sqrt{\sum_i e_i^2},\quad e_{\max}=\max_i|e_i|`}/>
          <KatexFormula latex={String.raw`\cos(x,y)=\frac{x^\top y}{\lVert x\rVert_2\lVert y\rVert_2},\quad \mathrm{SNR}=20\log_{10}\frac{\lVert x\rVert_2}{\lVert e\rVert_2}`}/>
          <p>x 是 FP32 结果，y 是所选精度的结果。L2 衡量整体差异，最大绝对误差看变化最大的一个数。余弦越接近 1，方向越相似。信噪比越高，相对误差通常越小。</p>
          <KatexFormula latex={String.raw`D_{\mathrm{KL}}(p\parallel q)=\sum_i p_i\ln\frac{p_i}{q_i}`}/>
          <p>p 是 FP32 对整个词表的预测概率，q 是所选精度的预测概率。两者都取最后一个输入位置。</p>
        </details>
        <div className={styles.metrics}>{Object.entries(result.results).map(([mode, measurement]) =>
          <PrecisionCard key={mode} mode={mode} measurement={measurement} />)}</div>
        {result.results.int8 && <small>INT8 使用逐行对称量化的二维权重，反量化后执行前向计算。</small>}
      </section>
      <LayerCurves result={result} />
      <PredictionTable result={result} />
    </>}
  </>;
}
