/// <reference types="vite/client" />
import { AdvancedHeading } from '../components/common/AdvancedHeading';
import { SECTION_GUIDES } from '../content/principleGuides';
import weightSurgeryArt from '../assets/illustrations/weight-surgery.jpg';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, ArrowUpRight, Grid2X2, ListPlus, ListTree, SlidersHorizontal } from 'lucide-react';
import { api, fetchPlane } from '../api/client';
import { extendedApi } from '../api/extended';
import { exactScalar } from '../components/common/ScalarFormat';
import { axisLabel } from '../components/micro/vectorSlice';
import { TensorStatsPanel } from '../components/inspector/TensorStatsPanel';
import { VirtualTensorGrid } from '../components/inspector/VirtualTensorGrid';
import { ParamTree } from '../components/params/ParamTree';
import { SurgeryStudioPanel } from '../components/params/SurgeryStudioPanel';
import { SvdAndNeighborsPanel } from '../components/params/SvdAndNeighborsPanel';
import styles from '../components/params/ParamsWorkbench.module.css';
import { MatrixHeatmapGL } from '../components/webgl/MatrixHeatmapGL';
import { useAppStore } from '../store/useAppStore';
import type { ModelSummary, ParameterInfo } from '../types/api';
import type { WeightEdit } from '../types/extended';

function useRead<T>(load: (signal: AbortSignal) => Promise<T>) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<{ load: typeof load; attempt: number; value?: T; error?: string }>();
  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal).then(value => {
      if (!controller.signal.aborted) setResult({ load, attempt, value });
    }).catch((reason: unknown) => {
      if (!controller.signal.aborted) setResult({ load, attempt, error: reason instanceof Error ? reason.message : String(reason) });
    });
    return () => controller.abort();
  }, [load, attempt]);
  const current = result?.load === load && result.attempt === attempt ? result : undefined;
  return { ...current, retry: () => setAttempt(count => count + 1) };
}

function Loading({ message, error, retry }: { message: string; error?: string; retry: () => void }) {
  return error
    ? <div role="alert">{error} <button onClick={retry}>重试</button></div>
    : <p role="status" className={styles.muted}>{message}</p>;
}

function ParamUsage({ traceId, paramName }: { traceId: string; paramName: string }) {
  const usage = useRead(useCallback(() => extendedApi.paramUsage(traceId, paramName), [traceId, paramName]));
  const jump = useAppStore(state => state.jumpToWorkbench);
  if (!usage.value) return <Loading message="正在查找使用此权重的算子…" {...usage} />;
  return usage.value.ops.length ? <div className={styles.usage}>
    {usage.value.ops.map(op => <button key={op.op_id} onClick={() => {
      jump('stepper', op.op_id);
    }}>
      <span title={op.op_type}>{op.display_name} <small>第 {op.op_index + 1} 步</small></span>
      <ArrowUpRight size={15} aria-label="在单步执行机中打开" />
    </button>)}
  </div> : <p className={styles.muted}>此次前向追踪没有使用该权重。</p>;
}

export function previewStride(shape: number[]): number {
  const rows = shape.at(-2) ?? 1;
  const cols = shape.at(-1) ?? 1;
  let step = 1;
  while (Math.ceil(rows / step) * Math.ceil(cols / step) > 262_144) step *= 2;
  return step;
}

export function weightCoordinate(shape: number[], row: number, col: number, step: number) {
  return shape.length === 1 ? [col * step] : [row * step, col * step];
}

export function selectedWeight(coord: number[] | null, step: number, cols: number, data?: Float32Array) {
  const selected: [number, number] | null = coord && coord.every(index => index % step === 0)
    ? [(coord.at(-2) ?? 0) / step, coord.at(-1)! / step] : null;
  return { selected, value: selected ? data?.[selected[0] * cols + selected[1]] : undefined };
}

function WeightInspector({ param, modelId, onAdd }: {
  param: ParameterInfo; modelId: string; onAdd: (edit: WeightEdit) => void;
}) {
  const traceId = useAppStore(state => state.activeTrace?.model_id === modelId ? state.activeTrace.trace_id : null);
  const preview = previewStride(param.shape);
  const [step, setStep] = useState(preview);
  const [coord, setCoord] = useState<number[] | null>(null);
  const [replacement, setReplacement] = useState('');
  const vector = param.shape.length === 1;
  const rows = Math.ceil((param.shape.at(-2) ?? 1) / step);
  const cols = Math.ceil(param.shape.at(-1)! / step);
  const plane = useRead(useCallback((signal: AbortSignal) =>
    fetchPlane(param.tensor_id, param.shape, [], step, signal), [param, step]));
  const meta = useRead(useCallback(() => param.stats ? Promise.resolve(param) : api.meta(param.tensor_id), [param]));
  const { selected, value } = selectedWeight(coord, step, cols, plane.value);
  const needsReplacement = value !== undefined && !Number.isFinite(value);
  const editValue = needsReplacement ? (replacement.trim() ? Number(replacement) : undefined) : value;
  function selectCell(point: number[]) {
    setCoord(point);
    setReplacement('');
  }
  const labels = useMemo(() => {
    const axis = (length: number) => Array.from({ length }, (_, i) => String(i * step));
    return { rowLabels: vector ? ['向量'] : axis(rows), colLabels: axis(cols) };
  }, [vector, rows, cols, step]);
  const matrix = plane.value && {
    data: plane.value, rows, cols, selected, ...labels,
    originalCoord: (row:number, col:number) => weightCoordinate(param.shape,row,col,step),
    onCellClick: (row: number, col: number) => selectCell(weightCoordinate(param.shape, row, col, step)),
  };
  return <div><div className={styles.inspector}>
    <div className={styles.stack}>
      <div className={styles.sectionHeading}>
        <small>{param.axis_names.map(axisLabel).join(' × ')} · {step === 1 ? '完整切片' : `每 ${step} 个坐标读取一个原始值`} · {rows} × {cols}</small>
        {preview > 1 && <label>切片精度 <select value={step} onChange={event => {
            setStep(Number(event.target.value));
            setCoord(null);
          }}>
            <option value={preview}>步长 {preview}× 预览</option>
            <option value={1}>原始 1×（无损）</option>
          </select></label>}
      </div>
      {matrix ? <>
        <MatrixHeatmapGL {...matrix} />
        <VirtualTensorGrid {...matrix} step={step} />
      </> : <div className="panel"><Loading message="正在读取权重切片…" {...plane} /></div>}
    </div>
    <aside className="inspect-right">
      <section className="panel"><h3>使用此参数的算子 <small>Trace</small></h3>
        {traceId ? <ParamUsage traceId={traceId} paramName={param.param_name} />
          : <p className={styles.muted}>运行当前模型的前向追踪后，可从这里跳转到对应算子。</p>}
      </section>
      {meta.value ? <TensorStatsPanel tensor={meta.value} onSelect={point => {
        if (point.some(i => i % step !== 0)) setStep(1);
        selectCell(point);
      }} /> : <div className="panel"><Loading message="正在计算全张量统计…" {...meta} /></div>}
    </aside></div>
    {coord && value !== undefined && <section className={`panel ${styles.selection}`} aria-label="选中权重的操作">
      <div><h3>选中的权重</h3><code>[{coord.join(', ')}]</code> <strong>{exactScalar(value)}</strong></div>
      {needsReplacement && <label>替换为有限值 <input type="number" step="any" value={replacement}
        onChange={event => setReplacement(event.target.value)} /></label>}
      <button className="primary" disabled={!Number.isFinite(editValue)} onClick={() => {
        if (editValue !== undefined && Number.isFinite(editValue)) onAdd({ param_name: param.param_name, coord, mode: 'set', value: editValue });
      }}><ListPlus size={16} /> 加入手术台编辑清单</button>
    </section>}
  </div>;
}

const tabs = [
  { id: 'matrix', title: '权重矩阵', icon: Grid2X2 },
  { id: 'spectrum', title: '谱分析与词嵌入', icon: Activity },
  { id: 'surgery', title: '手术台', icon: SlidersHorizontal },
] as const;

function ParameterHeading() {
  return <AdvancedHeading title="参数解剖与手术台"
    subtitle="点选权重矩阵中的一个格子，查看原始值，或在副本中修改它并对比预测。"
    guide={SECTION_GUIDES.tool_params} illustration={weightSurgeryArt} icon={SlidersHorizontal} />;
}

function Atlas({ model }: { model: ModelSummary }) {
  const params = useRead(useCallback(() => api.parameters(model.model_id), [model.model_id]));
  const selectedName = useAppStore(state => state.selectedParamName);
  const select = useAppStore(state => state.selectParam);
  const [tab, setTab] = useState<typeof tabs[number]['id']>('matrix');
  const [visitedSurgery, setVisitedSurgery] = useState(false);
  const [catalogOpen, setCatalogOpen] = useState(false);
  const [edits, setEdits] = useState<WeightEdit[]>([]);
  const [added, setAdded] = useState<WeightEdit | null>(null);
  const selected = selectedName === null ? params.value?.[0] : params.value?.find(p => p.param_name === selectedName);
  useEffect(() => {
    const state = useAppStore.getState();
    if (selected && state.selectedParamName === null && state.activeModelId === model.model_id && state.activeWorkbench === 'params') {
      select(selected.param_name);
    }
  }, [selected, selectedName, select, model.model_id]);
  function openSurgery() {
    setVisitedSurgery(true);
    setTab('surgery');
  }
  if (!params.value) return <main><ParameterHeading />
    <section className="panel"><Loading message="正在读取模型的参数目录…" {...params} /></section></main>;
  return <main className={styles.atlas}>
    <ParameterHeading />
    <div className={styles.catalog}>
    <button type="button" className={styles.catalogToggle} aria-expanded={catalogOpen}
      onClick={()=>setCatalogOpen(!catalogOpen)}><ListTree size={16}/>{catalogOpen?'收起':'打开'}参数目录</button>
    <ParamTree parameters={params.value} selectedName={selected?.param_name ?? null} onSelect={name=>{
      select(name);
      setCatalogOpen(false);
    }} />
    <div className={styles.workspace}>
      <div className={styles.tabs} role="group" aria-label="参数分析视图">
        {tabs.map(({ id, title, icon: Icon }) => <button key={id} aria-pressed={id === tab}
          onClick={() => id === 'surgery' ? openSurgery() : setTab(id)}><Icon size={16} /> {title}</button>)}
      </div>
      {tab !== 'surgery' && (selected ? <>
        <div className={styles.paramTitle}><h2>{selected.param_name}</h2>
          <small>[{selected.shape.join(' × ')}] · {selected.numel.toLocaleString()} 个参数
            {selected.tied_to && ` · 共享权重 ${selected.tied_to}`}</small>
        </div>
        {tab === 'matrix'
          ? <WeightInspector key={selected.tensor_id} param={selected} modelId={model.model_id} onAdd={edit => {
            setEdits(current => [...current, edit]);
            setAdded(edit);
            openSurgery();
          }} />
          : <SvdAndNeighborsPanel modelId={model.model_id} parameter={selected} />}
      </> : <p className="panel">请在目录中选择当前模型的参数。</p>)}
      {visitedSurgery && <div hidden={tab !== 'surgery'}>
        <SurgeryStudioPanel model={model} parameters={params.value} weightEdits={edits} added={added} onWeightEditsChange={next => { setAdded(null); setEdits(next); }} />
      </div>}
    </div>
    </div>
  </main>;
}

export default function ParamsWorkbench() {
  const model = useAppStore(state => state.models.find(item => item.model_id === state.activeModelId));
  const jump = useAppStore(state => state.jumpToWorkbench);
  return model ? <Atlas key={model.model_id} model={model} />
    : <main><ParameterHeading /><div className="panel">
      <p>请先加载模型以查看参数。</p><button onClick={() => jump('models')}>打开模型中心</button>
    </div></main>;
}
