import { useCallback, useEffect, useMemo, useState } from 'react';
import type { EChartsOption, LineSeriesOption } from 'echarts';
import { api } from '../../api/client';
import { useAppStore } from '../../store/useAppStore';
import type { JsonNumber, TraceSummary, TrajectoryResult } from '../../types/api';
import { StepperChart } from '../micro/StepperChart';

type Stage = TrajectoryResult['stage'];

// ECharts uses '-' for gaps. Neither the first L2 change nor a special scalar is zero.
function plotValue(scalar: JsonNumber | null): number | '-' {
  const value = typeof scalar === 'object' ? scalar?.value : scalar;
  return typeof value === 'number' && Number.isFinite(value) ? value : '-';
}

function trajectoryChart(labels: string[], series: LineSeriesOption[]): EChartsOption {
  return {
    color: ['#79e3c8', '#79b9ff', '#ffac86', '#d0afff', '#ead575', '#f393c7'],
    legend: { type: 'scroll', top: 0 },
    tooltip: { trigger: 'axis', confine: true },
    grid: { left: 10, right: 12, top: 36, bottom: 56, containLabel: true },
    xAxis: { type: 'category', data: labels, axisLabel: { formatter: (label: string) => label.split(' · ')[0] } },
    yAxis: { type: 'value', scale: true },
    dataZoom: [{ type: 'slider', height: 18, bottom: 8, showDetail: false, filterMode: 'none' }],
    series,
  };
}

function traceLine(name: string, data: (number | '-')[]): LineSeriesOption {
  return { name, data, type: 'line', showAllSymbol: true, symbolSize: 7, connectNulls: false };
}

interface TrackerProps {
  trace: TraceSummary;
  onSelectOp: (opId: string) => void;
}

function TrajectoryCurves({ result, trace, onSelectOp }: TrackerProps & { result: TrajectoryResult }) {
  const selectPoint = useCallback((index: number) => {
    const point = result.points[index];
    if (point) onSelectOp(point.op_id);
  }, [result, onSelectOp]);
  const [values, norms] = useMemo(() => {
    const names = new Map(trace.ops.map(op => [op.op_id, op.display_name]));
    const labels = result.points.map(point => [
      point.op_id, ...(point.layer_idx === null ? [] : [`第 ${point.layer_idx} 层`]), names.get(point.op_id) ?? point.op_type,
    ].join(' · '));
    return [
      trajectoryChart(labels, result.dims.map((dim, i) =>
        traceLine(`维度 ${dim}`, result.points.map(point => plotValue(point.values[i]))))),
      trajectoryChart(labels, [
        traceLine('L2 范数', result.points.map(point => plotValue(point.l2_norm))),
        traceLine('相邻检查点范数差', result.points.map(point => plotValue(point.l2_change))),
      ]),
    ];
  }, [result, trace]);
  return <>
    <p><small>共 {result.points.length} 个检查点。点击曲线节点可定位对应算子。</small></p>
    <h4>隐藏维度数值</h4>
    <StepperChart option={values} label="词元各维度的跨层演化曲线" onPointClick={selectPoint} />
    <h4>向量 L2 范数与相邻变化量</h4>
    <StepperChart option={norms} label="词元向量的 L2 范数及相邻检查点的范数差" onPointClick={selectPoint} />
  </>;
}

interface QueryProps extends TrackerProps {
  token: number;
  dims: number[];
  stage: Stage;
}

function TrajectoryQuery({ trace, token, dims, stage, onSelectOp }: QueryProps) {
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
  return <TrajectoryCurves result={result} trace={trace} onSelectOp={onSelectOp} />;
}

export function TrajectoryTracker({ trace, onSelectOp }: TrackerProps) {
  const pins = useAppStore(state => state.pinnedDims);
  const [token, setToken] = useState(0);
  const [stage, setStage] = useState<Stage>('residual');
  const [input, setInput] = useState('');
  const [added, setAdded] = useState<number[]>([]);
  const [removed, setRemoved] = useState<number[]>([]);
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
  return <section className="panel" aria-label="跨层维度轨迹追踪器">
    <div className="tools">
      <label>词元 <select value={token} onChange={event => setToken(Number(event.target.value))}>
        {trace.tokens.map((item, index) => <option key={index} value={index}>{index} · {item.display}</option>)}
      </select></label>
      <label>检查范围 <select value={stage} onChange={event => setStage(event.target.value as Stage)}>
        <option value="residual">残差流检查点 (Residual)</option>
        <option value="all_hidden">全部隐藏层算子 (All Hidden)</option>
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
    {!trace.tokens.length ? <p>当前记录没有可追踪的词元。</p> : !dims.length ? <p>添加一个维度以查看轨迹。</p> :
      <TrajectoryQuery key={`${trace.trace_id}/${token}/${stage}/${dims.join(',')}`} trace={trace} token={token} dims={dims} stage={stage} onSelectOp={onSelectOp} />}
  </section>;
}
