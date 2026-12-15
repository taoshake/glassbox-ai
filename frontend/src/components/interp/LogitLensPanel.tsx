import { ExperimentPlan } from './ExperimentPlan';
import { useMemo, useState, type FormEvent } from 'react';
import { KatexFormula } from '../common/KatexFormula';
import type { EChartsOption } from 'echarts';
import { extendedApi } from '../../api/extended';
import type { LogitLensCell, LogitLensResult } from '../../types/extended';
import { logitIntensity, logitRange, type LogitMetric } from './logit';
import { ChangedSettings, InterpChart, formatNumber, formatPercent, styles, useExperiment, type PanelProps } from './shared';

function stageLabel(stage: string) {
  if (stage === 'embedding') return '词嵌入';
  const match = /^layer\.(\d+)\.(post_attn|post_mlp)$/.exec(stage);
  return match ? `第 ${Number(match[1])+1} 层 · ${match[2] === 'post_attn' ? '注意力后' : '前馈后'}` : stage;
}

function cellColor(intensity: number | null, metric: LogitMetric) {
  if (intensity === null) return 'transparent';
  const hue = metric === 'entropy' ? 24 : 251;
  return `hsl(${hue} 55% ${98 - 25 * intensity}%)`;
}

function candidateChart(cell: LogitLensCell): EChartsOption {
  return {
    grid: { left: 5, right: 58, top: 10, bottom: 25, containLabel: true },
    tooltip: { trigger: 'axis', renderMode: 'richText', valueFormatter: value => formatPercent(Number(value)) },
    xAxis: {
      type: 'value', min: 0, splitNumber: 3,
      axisLabel: { formatter: value => formatPercent(value) },
    },
    yAxis: {
      type: 'category', inverse: true,
      data: cell.top_tokens.map(token => `${token.display} · ${token.id}`),
      axisLabel: { interval: 0, width: 95, overflow: 'truncate' },
    },
    series: [{
      type: 'bar', name: '候选概率', barMaxWidth: 15, itemStyle: { color: '#6654b8' },
      data: cell.top_tokens.map(token => token.prob),
      label: { show: true, position: 'right', formatter: item => formatPercent(Number(item.value)) },
    }],
  };
}

function trajectoryChart(result: LogitLensResult, position: number): EChartsOption {
  return {
    grid: { left: 6, right: 6, top: 57, bottom: 8, containLabel: true },
    tooltip: { trigger: 'axis', renderMode: 'richText', confine: true },
    legend: { data: ['熵（nat）', '最终目标词概率'] },
    xAxis: {
      type: 'category', data: result.stages.map(stageLabel),
      axisLabel: {
        hideOverlap: true, rotate: 26,
      },
    },
    yAxis: [
      { type: 'value', scale: true, name: 'nat', splitNumber: 3 },
      { type: 'value', min: 0, splitNumber: 3, axisLabel: { formatter: value => formatPercent(value) }, splitLine: { show: false } },
    ],
    series: [
      {
        name: '熵（nat）', type: 'line', itemStyle: { color: '#aa6243' },
        data: result.grid.map(row => row[position].entropy),
      },
      {
        name: '最终目标词概率', type: 'line', yAxisIndex: 1, itemStyle: { color: '#6654b8' },
        tooltip: { valueFormatter: value => formatPercent(Number(value)) },
        data: result.grid.map(row => row[position].final_top1_prob),
      },
    ],
  };
}

function CellDetail({ result, stage, position, onClose }: {
  result: LogitLensResult; stage: number; position: number; onClose: () => void;
}) {
  const cell = result.grid[stage][position];
  const token = result.tokens[position];
  const target = result.grid.at(-1)?.[position]?.top_tokens[0];
  const bars = useMemo(() => candidateChart(cell), [cell]);
  const lines = useMemo(() => trajectoryChart(result, position), [result, position]);
  return (
    <aside className={styles.detail} aria-label="所选单元格详情">
      <div className={styles.sectionHead}>
        <h3>第 {position + 1} 个词元 · {token.display}</h3>
        <button type="button" onClick={onClose}>关闭详情</button>
      </div>
      <span title={result.stages[stage]}>{stageLabel(result.stages[stage])}</span>
      <h4>候选概率（Top-{cell.top_tokens.length}）</h4>
      <div style={{ maxHeight: 330, overflowY: 'auto' }}>
        <InterpChart option={bars} height={Math.max(140, 48 + cell.top_tokens.length * 26)} label="当前阶段的下一词元候选概率" />
      </div>
      <h4>跨阶段分布熵与目标词概率</h4>
      {target && <p>最终目标词 <strong>{target.display}</strong> <small>ID {target.id}</small></p>}
      <InterpChart option={lines} height={235} label={`第 ${position+1} 个位置的分布熵与最终目标词概率随阶段的变化`} />
      <p>当前熵 {formatNumber(cell.entropy)} nat · 目标词概率 {formatPercent(cell.final_top1_prob)}</p>
    </aside>
  );
}

function LensMatrix({ result }: { result: LogitLensResult }) {
  const [metric, setMetric] = useState<LogitMetric>('final_top1_prob');
  const [selected, setSelected] = useState<[number, number] | null>(null);
  const range = useMemo(() => logitRange(result.grid, metric), [result, metric]);
  const formatMetric = metric === 'entropy' ? formatNumber : formatPercent;
  const metricLabel = metric === 'entropy' ? '分布熵' : '最终目标词概率';
  return (
    <section className={styles.section}>
      <div className={styles.sectionHead}>
        <h3>阶段 × 输入词元</h3>
        <label>着色指标 <select value={metric} onChange={event => setMetric(event.target.value as LogitMetric)}>
          <option value="final_top1_prob">最终目标词概率</option>
          <option value="entropy">分布熵（nat）</option>
        </select></label>
      </div>
      <div className={styles.toolbar}>
        <span>沿一列往下看。格内显示该阶段最可能的下一个词元及其概率，点击可查看候选。</span>
        {range && <small>{formatMetric(range[0])} <span aria-hidden="true" style={{
          display: 'inline-block', width: 48, height: 8,
          background: `linear-gradient(to right, ${cellColor(0, metric)}, ${cellColor(1, metric)})`,
        }} /> {formatMetric(range[1])}</small>}
      </div>
      <p className={styles.legendText}>{metric === 'entropy'
        ? '颜色越深，整个词表的概率越分散。'
        : '颜色越深，当前阶段给最后一层首选词元的概率越高。这个词元可能与格内的首选不同。'}</p>
      <details className={styles.formulas}>
        <summary>中间层的预测是怎么算的？</summary>
        <KatexFormula latex={String.raw`z^{(s)}= W_{\rm out}\,\mathrm{RMSNorm}(h^{(s)}),\quad p^{(s)}=\mathrm{softmax}(z^{(s)})`}/>
        <p>把阶段 s 的向量 h 作为列向量，借用模型最后的归一化和词表投影，得到候选分数 z。Softmax 把它们换成概率 p。</p>
        <KatexFormula latex={String.raw`H(p)=-\sum_i p_i\ln p_i`}/>
        <p>分布熵 H 汇总所有候选词元 i 的概率。概率集中在少数词元上时，熵通常较小。</p>
      </details>
      <div className={selected ? styles.split : undefined}>
        <div className={styles.scroll}>
          <table className={styles.table} aria-label="各阶段与输入词元位置的首选预测和概率">
            <thead><tr>
              <th scope="col">阶段 / 位置</th>
              {result.tokens.map((token, position) => (
                <th key={position} scope="col" title={`词元 ID ${token.id} · 原始位置 ${position}`}>第 {position+1} 个 · {token.display}</th>
              ))}
            </tr></thead>
            <tbody>{result.stages.map((stage, row) => (
              <tr key={stage}>
                <th scope="row" title={stage}>{stageLabel(stage)}</th>
                {result.grid[row].map((cell, position) => {
                  const top = cell.top_tokens[0];
                  const active = selected?.[0] === row && selected[1] === position;
                  return (
                    <td key={position}>
                      <button type="button" className={active ? `${styles.cell} ${styles.selected}` : styles.cell}
                        aria-pressed={active} title={`${stageLabel(stage)} · 第 ${position+1} 个位置 · ${metricLabel} ${formatMetric(cell[metric])}`}
                        style={{ background: cellColor(logitIntensity(cell[metric], range), metric), color: 'var(--ink)' }}
                        onClick={() => setSelected([row, position])}>
                        <strong>{top?.display ?? '无候选'}</strong>
                        {top && <span style={{ display: 'block' }}>{formatPercent(top.prob)}</span>}
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}</tbody>
          </table>
        </div>
        {selected && <CellDetail result={result} stage={selected[0]} position={selected[1]} onClose={() => setSelected(null)} />}
      </div>
    </section>
  );
}

export function LogitLensPanel({ modelId, promptText, addBos }: PanelProps) {
  const [text, setText] = useState(promptText);
  const [topK, setTopK] = useState('5');
  const [includeSublayers, setIncludeSublayers] = useState(true);
  const { run, result, error, busy, changed } = useExperiment<LogitLensResult>([text, topK, includeSublayers]);
  const count = Number(topK);
  const valid = text.length > 0 && Number.isInteger(count) && count >= 1 && count <= 100;

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!valid || busy) return;
    void run(() => extendedApi.logitLens({
      model_id: modelId, text, add_bos: addBos, top_k: count, include_sublayers: includeSublayers,
    }));
  }

  return (
    <>
      <form className={styles.controls} onSubmit={submit}>
        <label className={styles.field}>提示词
          <input required value={text} onChange={event => setText(event.target.value)} />
        </label>
        <label className={styles.field}>候选数（Top-K）
          <input type="number" min={1} max={100} step={1} required value={topK} onChange={event => setTopK(event.target.value)} />
        </label>
        <label className={styles.check} title="分别解码注意力层后与 MLP 层后的残差流">
          <input type="checkbox" checked={includeSublayers} onChange={event => setIncludeSublayers(event.target.checked)} />包含层内子阶段
        </label>
        <button type="submit" className={styles.run} disabled={!valid || busy}>{busy ? '正在解码…' : '运行 Logit Lens'}</button>
      </form>
      {error && <div className={styles.error} role="alert">{error}</div>}
      {busy && <p role="status">正在计算各阶段的词元分布…</p>}
      {!busy && changed && <ChangedSettings/>}
      {!result && !busy && !error && !changed && <ExperimentPlan kind="lens"/>}
      {result && <LensMatrix result={result} />}
    </>
  );
}
