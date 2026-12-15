import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsOption, LineSeriesOption } from 'echarts';
import { api } from '../../api/client';
import { useAppStore } from '../../store/useAppStore';
import type { JsonNumber, TraceSummary, TrajectoryResult } from '../../types/api';
import { StepperChart } from '../micro/StepperChart';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { ConceptHelp } from '../common/ConceptHelp';

type Stage = TrajectoryResult['stage'];

// ECharts uses '-' for gaps. Neither the first L2 change nor a special scalar is zero.
function plotValue(scalar: JsonNumber | null): number | '-' {
  const value = typeof scalar === 'object' ? scalar?.value : scalar;
  return typeof value === 'number' && Number.isFinite(value) ? value : '-';
}

function trajectoryChart(labels: string[], series: LineSeriesOption[]): EChartsOption {
  return {
    legend: { type: 'scroll', top: 0 },
    tooltip: { trigger: 'axis', confine: true },
    grid: { left: 15, right: 22, top: 34, bottom: labels.length > 8 ? 46 : 14, containLabel: true },
    xAxis: { type: 'category', data: labels, axisLabel: { hideOverlap: true, formatter: (label: string) => label.replace(' · ', '\n') } },
    yAxis: { type: 'value', scale: true },
    dataZoom: labels.length <= 8 ? [] : [{ type: 'slider', height: 18, bottom: 8, showDetail: false, filterMode: 'none' }],
    series,
  };
}

function traceLine(name: string, data: (number | '-')[]): LineSeriesOption {
  return { name, data, type: 'line', showAllSymbol: true, symbolSize: 7, connectNulls: false };
}

interface TrackerProps {
  trace: TraceSummary;
  onSelectOp: (opId: string, tokenIndex: number, dim?: number) => void;
}

function TrajectoryCurves({ result, trace, onSelectOp, expanded }: TrackerProps & { result: TrajectoryResult; expanded: boolean }) {
  const [chart, setChart] = useState<'values' | 'norms'>('values');
  const [exact, setExact] = useState(false);
  const names = useMemo(() => new Map(trace.ops.map(op => [op.op_id, op.display_name])), [trace.ops]);
  const selectPoint = useCallback((index: number) => {
    const point = result.points[index];
    if (point) onSelectOp(point.op_id, result.token_idx);
  }, [result, onSelectOp]);
  const [values, norms] = useMemo(() => {
    const labels = result.points.map(point => {
      const name = names.get(point.op_id) ?? point.op_type;
      const layer = point.layer_idx === null ? '' : `第 ${point.layer_idx + 1} 层 · `;
      return layer + name.replace(/\s*\(.+\)$/, '');
    });
    return [
      trajectoryChart(labels, result.dims.map((dim, i) =>
        traceLine(`维度 ${dim}`, result.points.map(point => plotValue(point.values[i]))))),
      trajectoryChart(labels, [
        traceLine('L2 范数', result.points.map(point => plotValue(point.l2_norm))),
        traceLine('相邻检查点范数差', result.points.map(point => plotValue(point.l2_change))),
      ]),
    ];
  }, [result, names]);
  function numberText(value: JsonNumber) {
    return exact && typeof value === 'number' ? exactScalar(value) : formatScalar(value, 6);
  }
  return <>
    <div className="trajectory-chart">
      <div className="tools">
        <strong>「{trace.tokens[result.token_idx]?.display}」的变化</strong>
        <button aria-pressed={chart==='values'} onClick={()=>setChart('values')}>各维度数值</button>
        <button aria-pressed={chart==='norms'} onClick={()=>setChart('norms')}>向量长度与变化量</button>
      </div>
      <p className="trajectory-hint">{chart === 'values'
        ? '每条线跟踪向量里的一个分量。点曲线上的圆点，查看这一步的原始向量。'
        : '向量长度用 L2 范数表示。相邻两步的长度相减，可以看出向量变长还是变短。'}</p>
      <StepperChart option={chart==='values' ? values : norms} label={chart==='values' ? '词元各维度的跨层演化曲线' : '词元向量的 L2 范数及相邻检查点的范数差'} onPointClick={selectPoint} />
    </div>
    {expanded && <>
    <div className="trajectory-heading"><h3>同一个词元，经过各步后的数值</h3>
      <label><input type="checkbox" checked={exact} onChange={event => setExact(event.target.checked)} /> 完整数值</label>
    </div>
    <p className="trajectory-hint">沿一列往下读，看同一维度在不同运算后的取值。点击运算名称可以回到该步。</p>
    <div className="trajectory-grid" tabIndex={0} aria-label="可滚动的跨层数值表"><table>
      <thead><tr><th scope="col">运算</th>{result.dims.map(dim => <th key={dim} scope="col">维度 {dim}{' '}
        <ConceptHelp label={`维度 ${dim} 的含义`}>{`这是词元向量中的第 ${dim + 1} 个数，从 0 开始编号。同一列的数值升高或降低，表示这个分量往正或负方向变化了。一个词元的含义由许多维度共同表达。`}</ConceptHelp>
      </th>)}</tr></thead>
      <tbody>{result.points.map(point => <tr key={point.op_id}>
        <th scope="row"><button type="button" onClick={() => onSelectOp(point.op_id, result.token_idx)}>
          {point.layer_idx !== null && <small>第 {point.layer_idx + 1} 层 · </small>}{names.get(point.op_id) ?? point.op_type}
        </button></th>
        {point.values.map((value, i) => <td key={result.dims[i]}><button type="button" title={`查看该步的维度 ${result.dims[i]}`}
          onClick={() => onSelectOp(point.op_id, result.token_idx, result.dims[i])}>{numberText(value)}</button></td>)}
      </tr>)}</tbody>
    </table></div>
    </>}
  </>;
}

interface QueryProps extends TrackerProps {
  expanded: boolean;
  token: number;
  dims: number[];
  stage: Stage;
}

function TrajectoryQuery({ expanded, trace, token, dims, stage, onSelectOp }: QueryProps) {
  const [result, setResult] = useState<TrajectoryResult | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    setError('');
    api.trajectory(trace.trace_id, token, dims, stage).then(data => {
      if (active) setResult(data);
    }).catch((reason: unknown) => {
      if (active) setError(reason instanceof Error ? reason.message : '读取轨迹失败');
    });
    return () => { active = false; };
  }, [trace.trace_id, token, dims, stage, attempt]);
  if (error) return <p role="alert">{error} <button onClick={() => setAttempt(n => n + 1)}>重试</button></p>;
  if (!result) return <p role="status">正在读取跨层轨迹…</p>;
  if (!result.points.length) return <p>本次执行没有符合所选范围的检查点。</p>;
  return <TrajectoryCurves expanded={expanded} result={result} trace={trace} onSelectOp={onSelectOp} />;
}

export function TrajectoryTracker({ trace, onSelectOp, initialToken = 0, onTokenChange, networkEntry }: TrackerProps & {
  initialToken?: number;
  onTokenChange?: (index: number) => void;
  networkEntry?: { layerNumber: number; open: (index: number) => void };
}) {
  const pins = useAppStore(state => state.pinnedDims);
  const [token, setToken] = useState(Math.max(0, Math.min(initialToken, trace.tokens.length - 1)));
  const [stage, setStage] = useState<Stage>('residual');
  const [input, setInput] = useState('');
  const [added, setAdded] = useState<number[]>([]);
  const [removed, setRemoved] = useState<number[]>([]);
  const [showRecords, setShowRecords] = useState(false);
  const width = useMemo(() => {
    const hidden = Object.values(trace.tensors).find(tensor =>
      tensor.axis_names.length === 2 && tensor.axis_names[0] === 'token' && tensor.axis_names[1] === 'hidden');
    return hidden?.shape[1];
  }, [trace.tensors]);
  const dims = useMemo(() => {
    const base = pins.filter(dim => width === undefined || dim < width);
    return [...new Set([...(base.length ? base : [0, 1, 2, 3]), ...added])]
      .filter(dim => (width === undefined || dim < width) && !removed.includes(dim));
  }, [pins, width, added, removed]);

  const candidate = Number(input.trim());
  const valid = /^\d+$/.test(input.trim()) && Number.isSafeInteger(candidate) && (width === undefined || candidate < width);
  const add = () => {
    if (!valid || dims.includes(candidate)) return;
    setAdded(old => [...old, candidate]);
    setRemoved(old => old.filter(dim => dim !== candidate));
    setInput('');
  };
  const remove = (dim: number) => {
    setAdded(old => old.filter(value => value !== dim));
    setRemoved(old => [...old, dim]);
  };
  return <section className="panel tracker" data-lesson-path="true" aria-label="跨层维度轨迹追踪器">
    <div className="tracker-top"><div>
    <h2>跟着一个词元穿过模型</h2>
    <p>{networkEntry ? '先选一个词元，进入层网络后就能找到它在矩阵中的那一行。' : '选择词元，展开记录可以比较同一分量经过不同运算后的值。'}</p>
    </div><div className="tools">
      <label>选择词元 <select value={token} onChange={event => {
        const index = Number(event.target.value);
        setToken(index);
        onTokenChange?.(index);
      }}>
        {trace.tokens.map((item, index) => <option key={index} value={index}>第 {index + 1} 个 · {item.display}</option>)}
      </select></label>
      {networkEntry && trace.tokens[token] && <button className="primary" onClick={() => networkEntry.open(token)}>
        在第 {networkEntry.layerNumber} 层网络中看「{trace.tokens[token].display}」</button>}
    </div></div>
    <details className="track-options" onToggle={event => setShowRecords(event.currentTarget.open)}>
      <summary>查看跨层数值和变化曲线设置</summary>
      {showRecords && <>
        <div className="tools">
          <label>检查范围 <select value={stage} onChange={event => setStage(event.target.value as Stage)}>
            <option value="residual">每层加回向量后（残差）</option>
            <option value="all_hidden">全部隐藏层运算</option>
          </select></label>
        </div>
        <h4>追踪维度</h4>
        <div className="tools">
          {dims.map(dim => <button key={dim} aria-label={`移除维度 ${dim}`} onClick={() => remove(dim)}>{dim} ×</button>)}
          <form className="tools" onSubmit={event => { event.preventDefault(); add(); }}>
            <label>维度编号 <input type="number" min={0} max={width === undefined ? undefined : width - 1}
              step={1} value={input} onChange={event => setInput(event.target.value)} /></label>
            <button disabled={!valid || dims.includes(candidate)}>添加维度</button>
          </form>
        </div>
        <small>自动纳入已置顶的隐藏维度{width === undefined ? '。' : `，当前编号范围为 0 至 ${width - 1}。`}</small>
      </>}
    </details>
        {!trace.tokens.length ? <p>当前记录没有可追踪的词元。</p> : !dims.length ? <p>添加一个维度以查看轨迹。</p> :
          <TrajectoryQuery expanded={showRecords} key={`${trace.trace_id}/${token}/${stage}/${dims.join(',')}`} trace={trace} token={token} dims={dims} stage={stage} onSelectOp={onSelectOp} />}
  </section>;
}
