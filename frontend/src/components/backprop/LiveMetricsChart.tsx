import { useMemo, useState } from 'react';
import type { EChartsOption } from 'echarts';
import { StepperChart } from '../micro/StepperChart';
import { KatexFormula } from '../common/KatexFormula';
import type { TrainingSessionSummary } from '../../types/extended';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import styles from './LiveTraining.module.css';

type Metrics = Pick<TrainingSessionSummary, 'steps' | 'losses' | 'lrs' | 'grad_norms' | 'samples' | 'latest'>;

function MetricCurve({ label, color, steps, values }: {
  label: string; color: string; steps: number[]; values: number[];
}) {
  const option = useMemo<EChartsOption>(() => ({
    grid: { top: 12, right: 12, bottom: 32, left: 8, containLabel: true },
    tooltip: { trigger: 'axis', confine: true, renderMode: 'richText' },
    xAxis: { type: 'category', data: steps, boundaryGap: false, name: '训练步', nameLocation: 'middle', nameGap: 22 },
    yAxis: { type: 'value', scale: true, splitNumber: 4, splitLine: { lineStyle: { color: '#e8e5f0', type: 'dashed' } } },
    series: [{ name: label, type: 'line', data: values, showSymbol: steps.length < 32, symbolSize: 5, itemStyle: { color },
      areaStyle: {color:{type:'linear',x:0,y:0,x2:0,y2:1,colorStops:[{offset:0,color:color+'33'},{offset:1,color:color+'04'}]}} }],
  }), [label, color, steps, values]);
  const last = values.at(-1);
  return <div className={styles.curve}>
    <div className={styles.curveTitle}><span>{label}</span>
      {last !== undefined && <strong style={{ color }} title={exactScalar(last)}>{formatScalar(last, 5)}</strong>}
    </div>
    <StepperChart label={label + '随训练步变化'} option={option} />
  </div>;
}

export function LiveMetricsChart({ session }: { session: Metrics }) {
  const [shown, setShown] = useState(12);
  const sampleStart = Math.max(0, session.samples.length - shown);
  return <>
    <section className="panel">
      <div className={styles.heading}><h3>实时指标 <small>Training Metrics</small></h3>
        {session.latest && <span title={exactScalar(session.latest.tokens_per_sec)}>
          吞吐率 <strong>{formatScalar(session.latest.tokens_per_sec, 1)}</strong> tokens/s
        </span>}
      </div>
      {session.steps.length ? <div className={styles.curves}>
        <MetricCurve label="训练损失 (Loss)" color="#305bd9" steps={session.steps} values={session.losses} />
        <MetricCurve label="余弦退火学习率 (LR)" color="#15788e" steps={session.steps} values={session.lrs} />
        <MetricCurve label="裁剪前梯度范数 (Grad Norm)" color="#ac5b28" steps={session.steps} values={session.grad_norms} />
      </div> : <p className={styles.muted}>完成第一步训练后显示实测曲线与吞吐率。</p>}
      <details className={styles.readChart}>
        <summary>这三条曲线怎样读？</summary>
        <p>左图是更新前在本批训练文本上得到的总损失。每步随机抽取起点，因此先看整体趋势。右图把所有参数的梯度连起来量长度，记录的是裁剪前的值。</p>
        <KatexFormula latex={String.raw`\eta_t=\eta_0\left[0.1+0.45\left(1+\cos\frac{\pi t}{T}\right)\right]`}/>
        <p>中图是每一步实际使用的学习率。η₀ 是设置里的学习率，t 从 1 起算，T 是计划总步数。到最后一步，学习率降为设置值的十分之一。</p>
      </details>
    </section>
    <section className="panel">
      <h3>续写演化 <small>Generation History</small></h3>
      <p className={styles.muted}>每次更新后，用相同的提示词连续选 4 次概率最高的词元。提示词和续写一起显示。</p>
      {session.samples.length ? <>
        <ol className={styles.samples} aria-label="各训练步的续写，最新在前">
          {session.samples.slice(sampleStart).map((sample, offset) => {
            const step = session.steps[sampleStart + offset];
            return <li key={step}><span>第 {step} 步</span><samp>{sample || '（空文本）'}</samp></li>;
          }).reverse()}
        </ol>
        {sampleStart > 0 && <button type="button" onClick={() => setShown(count => count + 24)}>查看更早续写</button>}
      </> : <p className={styles.muted}>每完成一步，模型都会从设定的提示词续写。</p>}
    </section>
  </>;
}
