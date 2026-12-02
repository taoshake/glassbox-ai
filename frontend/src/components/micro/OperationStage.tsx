import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { X } from 'lucide-react';
import type { EChartsOption, LineSeriesOption } from 'echarts';
import { api, fetchPlane } from '../../api/client';
import { useAppStore } from '../../store/useAppStore';
import type { DeltaSummary, FormattedScalar, OpRecord, ProvenanceResult, Slot, TensorRef, TraceSummary } from '../../types/api';
import { KatexFormula } from '../common/KatexFormula';
import { exactScalar } from '../common/ScalarFormat';
import { SourceCodeViewer } from '../common/SourceCodeViewer';
import { VirtualTensorGrid } from '../inspector/VirtualTensorGrid';
import { MatrixHeatmapGL } from '../webgl/MatrixHeatmapGL';
import { ProvenancePanel } from './ProvenancePanel';
import { scalarText as actualText } from './provenanceFormat';
import { StepperChart } from './StepperChart';
import { VectorLesson } from './VectorLesson';
import { outputCursor, type VectorCursor } from './vectorSlice';
import styles from './OperationStage.module.css';

interface Position {
  fixed: number[];
  coord: number[] | null;
}
interface PaneSelection extends Position {
  slot: number;
}
const initialSelection: PaneSelection = { slot: 0, fixed: [], coord: null };
const shapeText = (tensor: TensorRef) => `[${tensor.shape.join(' × ')}]`;
const scalarText = (value: number | null) => value === null ? '—' : exactScalar(value);

function PlaneData({ tensor, fixed, coord, grid, onCell }: {
  tensor: TensorRef; fixed: number[]; coord: number[] | null; grid: boolean; onCell: (coord: number[]) => void;
}) {
  const [data, setData] = useState<Float32Array>();
  const [error, setError] = useState('');
  useEffect(() => {
    const request = new AbortController();
    fetchPlane(tensor.tensor_id, tensor.shape, fixed, 1, request.signal)
      .then(values => { if (!request.signal.aborted) setData(values); })
      .catch(reason => { if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : '张量切片读取失败。'); });
    return () => request.abort();
  }, [tensor, fixed]);
  if (error) return <p role="alert">{error}</p>;
  if (!data) return <p role="status">正在读取张量切片…</p>;
  const cols = tensor.shape.at(-1)!;
  const vector = tensor.shape.length === 1;
  const rows = vector ? 1 : tensor.shape.at(-2)!;
  const selected: [number, number] | null = coord ? [vector ? 0 : coord.at(-2)!, coord.at(-1)!] : null;
  const onCellClick = (row: number, col: number) => onCell(vector ? [col] : [...fixed, row, col]);
  const props = { data, rows, cols, selected, onCellClick };
  return grid ? <VirtualTensorGrid {...props} /> : <MatrixHeatmapGL {...props} />;
}

function TensorPlane({ tensor, position, onChange, heatOnly = false }: {
  tensor: TensorRef; position: Position; onChange: (position: Position) => void; heatOnly?: boolean;
}) {
  const [grid, setGrid] = useState(false);
  const inspectTensor = useAppStore(state => state.inspectTensor);
  const jump = useAppStore(state => state.jumpToWorkbench);
  const fixed = useMemo(() => tensor.shape.slice(0, -2).map((_, i) => position.fixed[i] ?? 0), [tensor, position.fixed]);
  const inspect = () => {
    const coord = position.coord ?? [...fixed, ...tensor.shape.slice(-2).map(() => 0)];
    inspectTensor(tensor.tensor_id, coord);
    jump('tensor');
  };
  return <>
    <p className={styles.axes}><code>{shapeText(tensor)}</code> · {tensor.axis_names.join(' × ')}</p>
    <div className="tools">
      {fixed.map((value, axis) => {
        const axisName = tensor.axis_names[axis];
        const label = ['head', 'kv_head'].includes(axisName) ? '注意力头 (Head)' : `切片轴 ${axisName}`;
        return <label key={axis}>{label} <input type="number" min={0} max={tensor.shape[axis] - 1}
          value={value} onChange={event => {
            const next = event.currentTarget.valueAsNumber;
            if (Number.isInteger(next) && next >= 0 && next < tensor.shape[axis])
              onChange({ fixed: fixed.map((v, i) => axis === i ? next : v), coord: null });
          }} /></label>;
      })}
      {!heatOnly && <><button aria-pressed={!grid} onClick={() => setGrid(false)}>热力图</button>
        <button aria-pressed={grid} onClick={() => setGrid(true)}>数值表</button></>}
      <button onClick={inspect}>在张量显微镜中查看</button>
    </div>
    <PlaneData key={JSON.stringify([tensor.tensor_id, fixed])} tensor={tensor} fixed={fixed} grid={grid}
      coord={position.coord} onCell={coord => onChange({ fixed: position.fixed, coord })} />
  </>;
}

function SlotPanel({ output = false, slots, trace, selection, onChange, supportsProvenance }: {
  output?: boolean; slots: Slot[]; trace: TraceSummary; selection: PaneSelection;
  onChange: (next: PaneSelection) => void; supportsProvenance?: boolean;
}) {
  const title = output ? '输出张量' : '输入张量';
  const slot = slots[selection.slot];
  const tensor = slot && trace.tensors[slot.tensor_id];
  return <section className={`panel ${styles.pane}`}>
    <h3>{title} <small>{output ? 'Output' : 'Input'}</small></h3>
    {slot ? <>
      <label>{output ? '输出槽' : '输入槽'} <select aria-label={`${title}槽`} value={selection.slot}
        onChange={event => onChange({ ...initialSelection, slot: Number(event.target.value) })}>
        {slots.map((binding, i) => <option key={binding.slot} value={i}>{binding.slot}</option>)}
      </select></label>
      {output && <p className={styles.hint}>{supportsProvenance
        ? '点击任意输出单元格，展开该数值的精确标量算式拆解。' : '此算子未提供标量溯源，可点选单元格查看数值。'}</p>}
      {tensor ? <TensorPlane tensor={tensor} position={selection}
        onChange={next => onChange({ slot: selection.slot, ...next })} /> : <p>缺少所选张量的元数据。</p>}
    </> : <p>此步骤没有{title}槽。</p>}
  </section>;
}

function OperatorCore({ trace, op }: { trace: TraceSummary; op: OpRecord }) {
  const [showSource, setShowSource] = useState(false);
  const selectParam = useAppStore(state => state.selectParam);
  const inspect = useAppStore(state => state.inspectTensor);
  const jump = useAppStore(state => state.jumpToWorkbench);
  return <section className={`panel ${styles.core}`}>
    <h3>公式与权重 <small>{op.op_type}</small></h3>
    <KatexFormula latex={op.formula_latex} />
    {op.params.length > 0 && <><h4>关联权重 (Parameters)</h4><div className="tools">
      {op.params.map(param => <div key={param.slot}>
        <p><code>{param.param_name}</code> {trace.tensors[param.tensor_id] && shapeText(trace.tensors[param.tensor_id])}</p>
        <div className="tools"><button onClick={() => {
          inspect(param.tensor_id, undefined, param.param_name); jump('tensor');
        }}>查看本次运算的权重</button>
          <button onClick={() => selectParam(param.param_name)}>分析当前模型参数</button></div>
      </div>)}
    </div></>}
    {Object.keys(op.attributes).length > 0 && <><h4>算子属性 (Attributes)</h4><dl className={styles.attributes}>
      {Object.entries(op.attributes).map(([name, value]) => <div key={name}><dt>{name}</dt>
        <dd>{typeof value === 'string' ? value : JSON.stringify(value)}</dd></div>)}
    </dl></>}
    <details onToggle={event => setShowSource(event.currentTarget.open)}>
      <summary>参考源码 · 第 {op.source_ref.start_line}–{op.source_ref.end_line} 行</summary>
      {showSource && <SourceCodeViewer {...op.source_ref} />}
    </details>
  </section>;
}

// Each tensor has its own bin edges. Draw each bin over its actual numeric interval.
function HistogramOverlay({ input, output }: { input?: TensorRef; output?: TensorRef }) {
  const option = useMemo<EChartsOption>(() => {
    const series: LineSeriesOption[] = [];
    for (const [name, tensor] of [['输入', input], ['输出', output]] as const) {
      const hist = tensor?.stats?.histogram;
      if (!hist?.counts.length) continue;
      series.push({
        name, type: 'line', showSymbol: false, areaStyle: { opacity: 0.22 }, lineStyle: { width: 1.5 },
        data: hist.counts.flatMap((count, i) => [[hist.bin_edges[i], count], [hist.bin_edges[i + 1], count]]),
      });
    }
    return {
      legend: { data: series.map(line => line.name as string) }, tooltip: { trigger: 'axis' },
      grid: { left: 12, right: 20, top: 50, bottom: 32, containLabel: true },
      xAxis: { type: 'value', name: '数值', nameLocation: 'middle', nameGap: 24, scale: true },
      yAxis: { type: 'value', name: '元素数', minInterval: 1 }, series,
    };
  }, [input, output]);
  if (!input || !output) return <p>此步骤缺少可配对的输入与输出。</p>;
  return <>
    <p>输入 <code>{shapeText(input)}</code> → 输出 <code>{shapeText(output)}</code></p>
    <p className={styles.axes}>{input.axis_names.join(' × ')} → {output.axis_names.join(' × ')}</p>
    {input.stats && output.stats ? <StepperChart label="输入与输出的有限值分布（各 64 桶）" option={option} />
      : <p>此张量对缺少分布统计。</p>}
  </>;
}

const metrics = [
  ['L2 差异', 'l2_diff'], ['平均绝对差', 'mean_abs_diff'], ['最大绝对差', 'max_abs_diff'],
  ['余弦相似度', 'cosine_similarity'], ['范数伸缩比', 'norm_ratio'],
] as const;
function DeltaLens({ trace, op, position, onChange, locate }: {
  trace: TraceSummary; op: OpRecord; position: Position; onChange: (next: Position) => void; locate: (coord: number[]) => void;
}) {
  const delta: DeltaSummary = op.delta;
  const input = trace.tensors[delta.input_tensor_id ?? op.inputs[0]?.tensor_id];
  const output = trace.tensors[delta.output_tensor_id ?? op.outputs[0]?.tensor_id];
  const inputSlot = op.inputs.find(binding => binding.tensor_id === input?.tensor_id);
  const outputSlot = op.outputs.find(binding => binding.tensor_id === output?.tensor_id);
  const difference = delta.delta_tensor_id && trace.tensors[delta.delta_tensor_id];
  return <section className={`panel ${styles.delta}`}>
    <h3>前后变化透镜 <small>Delta Lens</small></h3>
    {inputSlot && outputSlot && <p className={styles.axes}>输入槽 <code>{inputSlot.slot}</code> → 输出槽 <code>{outputSlot.slot}</code></p>}
    {delta.comparable ? <>
      <dl className={styles.metrics}>{metrics.map(([label, field]) => <div key={field}>
        <dt>{label}</dt><dd>{scalarText(delta[field])}</dd></div>)}</dl>
      <div className={styles.comparison}>
        <div><h4>变化最大的坐标 (Top 10)</h4>
          {delta.top_changed?.length ? <div className={styles.tableScroll}><table><thead><tr>
            {['定位坐标', '输入', '输出', '差值'].map(text => <th key={text}>{text}</th>)}
          </tr></thead><tbody>{delta.top_changed.slice(0, 10).map(point => <tr key={point.index.join()}>
            <td><button title="同时定位输入、输出和差值切片" onClick={() => locate(point.index)}>[{point.index.join(', ')}]</button></td>
            <td>{scalarText(point.before)}</td><td>{scalarText(point.after)}</td><td>{scalarText(point.delta)}</td>
          </tr>)}</tbody></table></div> : <p>没有可比较的有限值坐标。</p>}
        </div>
        <div><h4>差值热力图 (Y − X)</h4>{difference ? <TensorPlane heatOnly tensor={difference} position={position} onChange={onChange} />
          : <p>缺少差值张量。</p>}</div>
      </div>
    </> : <><h4>维度映射与有限值分布 (64 桶)</h4><HistogramOverlay input={input} output={output} /></>}
  </section>;
}

function CellProvenance({ trace, op, selection }: { trace: TraceSummary; op: OpRecord; selection: PaneSelection }) {
  const [result, setResult] = useState<ProvenanceResult>();
  const [actual, setActual] = useState<FormattedScalar>();
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!selection.coord) return;
    let current = true;
    const slot = op.outputs[selection.slot];
    const request = op.supports_provenance
      ? api.provenance(trace.trace_id, op.op_id, { output_coord: selection.coord, top_k_contributors: 32,
        ...(op.outputs.length > 1 && { output_slot: slot.slot }) }).then(value => { if (current) setResult(value); })
      : api.value(slot.tensor_id, selection.coord).then(value => { if (current) setActual(value); });
    request.catch(reason => { if (current) setError(reason instanceof Error ? reason.message : '读取本次数值失败。'); });
    return () => { current = false; };
  }, [trace.trace_id, op, selection, attempt]);
  if (result) return <ProvenancePanel op={op} result={result} trace={trace} />;
  if (actual) return <section className="panel"><h3>{op.display_name}</h3><p>{op.zh_explain}</p>
    <p>坐标 [{selection.coord?.join(', ')}] 的实际输出是 <strong>{actualText(actual)}</strong>。</p>
    <p>这一步记录了输出和运算规则，未记录该坐标的逐项算式。</p>
    {op.formula_latex && <KatexFormula latex={op.formula_latex} />}
  </section>;
  return <section className="panel" aria-live="polite">
    <h3>标量显微镜 <small>Scalar Microscope</small></h3>
    {error ? <><p role="alert">{error}</p><button onClick={() => { setError(''); setAttempt(n => n + 1); }}>重试溯源</button></>
      : <p>正在溯源输出坐标 [{selection.coord?.join(', ')}]…</p>}
  </section>;
}

function ScalarDrawer({ children, close }: { children: ReactNode; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const title = useId();
  const closeRef = useRef(close);
  closeRef.current = close;
  useLayoutEffect(() => {
    const el = dialog.current!;
    const trigger = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const mobile = window.matchMedia('(max-width: 899px)');
    function open() {
      if (el.open) el.close();
      if (mobile.matches) el.showModal();
      else el.show();
    }
    function escape(event: KeyboardEvent) {
      if (event.key === 'Escape' && !event.defaultPrevented) {
        event.preventDefault();
        closeRef.current();
      }
    }
    open();
    mobile.addEventListener('change', open);
    window.addEventListener('keydown', escape);
    return () => {
      mobile.removeEventListener('change', open);
      window.removeEventListener('keydown', escape);
      el.close();
      if (trigger?.isConnected && (el.contains(document.activeElement) || document.activeElement === document.body))
        trigger.focus({preventScroll: true});
    };
  }, []);
  return createPortal(<dialog className={styles.drawer} ref={dialog} aria-labelledby={title}
    onCancel={event => { event.preventDefault(); close(); }}>
    <div className={styles.drawerHead}><h2 id={title}>这个数字怎样算出来？</h2>
      <button type="button" onClick={close} aria-label="关闭标量计算过程"><X size={18} /></button>
    </div>
    <div className={styles.drawerBody}>{children}</div>
  </dialog>, document.body);
}

export function OperationStage({ trace, op, cursor, onMove, fullPrecision, onPrecision, initialOutput = 0, initialCoord, initialVectorOpen = false, onOutputSlotChange }: {
  trace: TraceSummary; op: OpRecord; cursor: VectorCursor; onMove: (key: string, value: number) => void;
  fullPrecision: boolean; onPrecision: (full: boolean) => void; initialOutput?: number; initialCoord?: number[]; initialVectorOpen?: boolean;
  onOutputSlotChange?: (slot: number) => void;
}) {
  const [input, setInput] = useState(initialSelection);
  const [output, setOutput] = useState({...initialSelection, slot: initialOutput});
  const [delta, setDelta] = useState<Position>(initialSelection);
  const [advanced, setAdvanced] = useState(false);
  useEffect(() => {
    if (initialCoord) setOutput({slot: initialOutput, fixed: initialCoord.slice(0, -2), coord: initialCoord});
  }, [initialCoord, initialOutput]);
  const selectOutput = (next: PaneSelection) => {
    if (next.slot !== output.slot) onOutputSlotChange?.(next.slot);
    const binding = op.outputs[next.slot];
    const ref = binding && trace.tensors[binding.tensor_id];
    if (ref && next.coord) {
      const nextPosition = outputCursor(ref, op, binding.slot, next.coord);
      for (const [key, value] of Object.entries(nextPosition)) {
        if (cursor[key] !== value) onMove(key, value);
      }
    }
    setOutput(next);
  };
  const inspectCell = (coord: number[]) => {
    selectOutput({ slot: output.slot, fixed: coord.slice(0, -2), coord });
  };
  const locate = (coord: number[]) => {
    const next = { coord, fixed: coord.slice(0, -2) };
    const inputSlot = op.inputs.findIndex(slot => slot.tensor_id === op.delta.input_tensor_id);
    const outputSlot = op.outputs.findIndex(slot => slot.tensor_id === op.delta.output_tensor_id);
    setInput({ ...next, slot: Math.max(0, inputSlot) });
    selectOutput({ ...next, slot: Math.max(0, outputSlot) });
    setDelta(next);
  };
  return <div className={styles.stage} data-inspecting={!!output.coord || undefined}>
    <section className={styles.currentStep}>
      <h3>{op.display_name}</h3><p>{op.op_type === 'attn.qk_matmul'
        ? '打分矩阵的每一行对应一个提问的词元。沿这行往右看，分数越高，表示它的查询向量和该列词元的键向量越匹配。'
        : op.zh_explain}</p>
      <VectorLesson trace={trace} op={op} cursor={cursor} fullPrecision={fullPrecision} onPrecision={onPrecision} onMove={(axis, value) => {
        if (cursor[axis] === value) return;
        setOutput({...initialSelection, slot: output.slot});
        onMove(axis, value);
      }} outputIndex={output.slot} onOutputChange={slot => selectOutput({...initialSelection, slot})}
        onInspect={inspectCell} selected={output.coord} closeInspect={() => setOutput({...output, coord: null})}
        initialVectorOpen={initialVectorOpen}/>
    </section>
    {output.coord && <ScalarDrawer close={() => setOutput({...output, coord: null})}>
      <CellProvenance key={JSON.stringify([output.slot, output.coord])} trace={trace} op={op} selection={output} />
    </ScalarDrawer>}
    <details className={styles.advanced} onToggle={event => setAdvanced(event.currentTarget.open)}>
      <summary>查看公式、参数与完整张量</summary>
      {advanced && <div className={styles.panes}>
        <OperatorCore trace={trace} op={op} />
        <SlotPanel slots={op.inputs} selection={input} onChange={setInput} trace={trace} />
        <SlotPanel output slots={op.outputs} selection={output} onChange={selectOutput} trace={trace} supportsProvenance={op.supports_provenance} />
        <DeltaLens trace={trace} op={op} position={delta} onChange={setDelta} locate={locate} />
      </div>}
    </details>
  </div>;
}
