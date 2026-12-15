import { useEffect, useId, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { ChevronLeft, ChevronRight, CornerDownRight, MoveHorizontal } from 'lucide-react';
import { fetchTensorSlice } from '../../api/client';
import { useAppStore } from '../../store/useAppStore';
import type { OpRecord, Slot, TensorRef, TraceSummary } from '../../types/api';
import { exactScalar } from '../common/ScalarFormat';
import { VectorMatrixMap } from '../common/VectorMatrixMap';
import { axisLabel, comparableVectorPair, coordinateKey, vectorPageSize, vectorValue, vectorWindow, type VectorCursor } from './vectorSlice';
import styles from './VectorLesson.module.css';

interface VectorNavigation {
  cursor: VectorCursor;
  onMove: (key: string, value: number) => void;
}

const slotNames: Record<string, string> = {
  x: '主输入', ids: '词元编号', lhs: '左项', rhs: '右项', out: '结果',
  q: '查询向量', k: '键向量', v: '值向量', p: '注意力概率', scores: '分数', probs: '概率',
  cos: '余弦', sin: '正弦', weights: '入选权重', indices: '专家编号', gate: '门控向量',
  sigmoid: '门控系数', rsqrt: '均方根倒数', row_max: '行最大值', exp: '指数值', x_sq: '平方值',
  mean_sq: '平方均值', x_norm: '归一化向量',
};
export function slotLabel(slot:string) {
  const expert = /^expert_(\d+)$/.exec(slot);
  return expert ? '专家 '+expert[1]+' 的输出' : slotNames[slot] ?? slot;
}

function routedPositions(tensor: TensorRef, op: OpRecord, trace: TraceSummary) {
  if (op.op_type !== 'moe.weighted_combine' || !tensor.axis_names.includes('routed_token')) return op.attributes.routed_tokens;
  return trace.ops.find(step => step.outputs.some(slot => slot.tensor_id === tensor.tensor_id))?.attributes.routed_tokens;
}

function SlotPicker({ slots, index, onChange, label }: {
  slots: Slot[]; index: number; onChange: (index: number) => void; label: string;
}) {
  if (slots.length <= 1) return null;
  return <label>{label}<select value={index} onChange={event => onChange(Number(event.target.value))}>
    {slots.map((item, i) => <option value={i} key={item.slot} title={item.slot}>{slotLabel(item.slot)}</option>)}
  </select></label>;
}

function ValueRows({ tensor, before, delta, fixed, start, end, onInspect, selected, focusIndex, fullPrecision, rowLabel, scroll }: {
  tensor: TensorRef; before?: TensorRef; delta?: TensorRef; fixed: number[]; start: number; end: number;
  onInspect?: (coord: number[]) => void; selected: number[] | null; focusIndex?: number; fullPrecision: boolean;
  rowLabel: (index: number) => string | undefined;
  scroll: RefObject<HTMLDivElement | null>;
}) {
  const [values, setValues] = useState<Float32Array[]>();
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const activeButton = useRef<HTMLButtonElement>(null);
  const lessonTarget = useAppStore(state=>state.lessonTarget);
  const lessonRow = useRef<HTMLTableRowElement>(null);
  const showLesson = lessonTarget?.tensorId === tensor.tensor_id && focusIndex === lessonTarget.index;
  const large = end - start > 128;
  const virtual = useVirtualizer({count: end - start, getScrollElement: () => scroll.current,
    estimateSize: () => 36, overscan: 6, enabled: large, scrollPaddingStart: 36});
  useEffect(() => {
    let live = true;
    const tensors = [before, tensor, delta].filter((ref): ref is TensorRef => !!ref);
    Promise.all(tensors.map(async ref => {
      // Keep expanded vocabulary rows below the API's per-slice limit.
      const block = 65536;
      const merged = end - start > block ? new Float32Array(end - start) : null;
      for (let from = start; from < end; from += block) {
        const until = Math.min(end, from + block);
        const response = await fetchTensorSlice(ref.tensor_id, {fixed_axes: fixed, col_start: from, col_end: until});
        if (response.data.length !== until - from) throw new Error('收到的切片长度与所选范围不一致。');
        if (!merged) return response.data;
        merged.set(response.data, from - start);
        if (!live) break;
      }
      return merged!;
    })).then(next => { if (live) setValues(next); })
      .catch(reason => { if (live) setError(reason instanceof Error ? reason.message : '暂时无法读取数值。'); });
    return () => { live = false; };
  }, [tensor, before, delta, fixed, start, end, attempt]);
  useEffect(() => {
    if (large && values && focusIndex !== undefined) virtual.scrollToIndex(focusIndex - start, {align: 'auto'});
  }, [large, values, focusIndex, start, virtual]);
  useEffect(()=>{
    if (!showLesson || !values || large || end-start!==1) return;
    const frame=requestAnimationFrame(()=>lessonRow.current?.scrollIntoView({block:'nearest'}));
    return ()=>cancelAnimationFrame(frame);
  },[showLesson,values,large,start,end]);
  useEffect(() => {
    if (!values || !selected || !window.matchMedia('(min-width: 900px)').matches) return;
    const frame = requestAnimationFrame(() => activeButton.current?.scrollIntoView({block: 'nearest', inline: 'nearest'}));
    return () => cancelAnimationFrame(frame);
  }, [selected, values]);

  const magnitude = useMemo(() => {
    let maximum = 0;
    for (const column of values ?? []) for (const value of column) {
      if (Number.isFinite(value)) maximum = Math.max(maximum, Math.abs(value));
    }
    return maximum;
  }, [values]);
  const width = 2 + Number(!!before) + Number(!!delta);
  if (error) return <tr><td colSpan={width} role="alert">{error} <button onClick={() => { setError(''); setAttempt(n => n + 1); }}>重新读取</button></td></tr>;
  if (!values) return <tr><td colSpan={width} role="status">正在读取所选坐标…</td></tr>;
  const visible = large ? virtual.getVirtualItems() : [];
  const spacer = (height: number) => height > 0 && <tr aria-hidden="true"><td colSpan={width} style={{height, padding: 0, border: 0}} /></tr>;
  const indices = large ? visible.map(item => item.index) : Array.from({length: end - start}, (_, i) => i);
  return <>{large && spacer(visible[0]?.start ?? 0)}{indices.map(i => {
    const coord = [...fixed, start + i];
    const label = rowLabel(start + i);
    const chosen = !!onInspect && selected?.join() === coord.join();
    const lesson = showLesson && lessonTarget.index===start+i;
    return <tr key={i} ref={lesson?lessonRow:undefined} style={large ? {height: 36} : undefined} data-focused={focusIndex === start + i || chosen || undefined}>
      <th scope="row">{start + i}{(label || lesson) && <span className={styles.rowLabel}>{lesson ? lessonTarget.token : label}</span>}</th>
      {values.map((column, j) => {
        const number = column[i];
        const value = vectorValue(number, fullPrecision);
        const exact = exactScalar(number);
        const length = Number.isFinite(number) && magnitude ? Math.abs(number) / magnitude * 50 : 0;
        const isOutput = j === Number(!!before) && !!onInspect;
        return <td key={j} title={`坐标 [${coord.join(', ')}] · 完整数值 ${exact}`} className={isOutput ? styles.output : undefined}>
          <div className={styles.reading}><span aria-hidden="true" className={styles.bar}
            data-special={Number.isFinite(number) ? undefined : Number.isNaN(number) ? 'nan' : number < 0 ? 'negative' : 'positive'}>
            <i data-negative={number < 0} style={{width: length + '%'}}/>
          </span>{isOutput
          ? <button ref={chosen ? activeButton : undefined} aria-label={`查看输出坐标 [${coord.join(', ')}] 的计算过程，值为 ${exact}`}
            data-cell-selected={chosen} aria-pressed={chosen} onClick={() => onInspect(coord)}>{value}<CornerDownRight size={12}/></button>
          : <span>{value}</span>}</div>
          {lesson && isOutput && !large && <span className={styles.lessonResult}>
            「{lessonTarget.token}」的概率 {number.toLocaleString('zh-CN',{style:'percent',maximumSignificantDigits:4})}
          </span>}
        </td>;
      })}
    </tr>;
  })}{large && spacer(virtual.getTotalSize() - (visible.at(-1)?.end ?? 0))}</>;
}

function VectorTable({ tensor, before, delta, op, slot, cursor, onMove, onInspect, selected, label, fullPrecision, onPrecision, trace }: VectorNavigation & {
  tensor: TensorRef; before?: TensorRef; delta?: TensorRef; op: OpRecord; slot: string; label: string;
  onInspect?: (coord: number[]) => void; selected: number[] | null; fullPrecision: boolean;
  onPrecision: (value: boolean) => void; trace: TraceSummary;
}) {
  const { fixed, start: pageStart, end: pageEnd, extent, axis, pageKey } = useMemo(
    () => vectorWindow(tensor, op, slot, cursor, routedPositions(tensor, op, trace)), [tensor, op, slot, cursor, trace]);
  const [expanded, setExpanded] = useState(false);
  const lessonTarget = useAppStore(state=>state.lessonTarget);
  const [showNearby, setShowNearby] = useState(false);
  const lesson = lessonTarget?.tensorId===tensor.tensor_id && lessonTarget.index===cursor[pageKey];
  const single = lesson && !showNearby;
  const [overflows, setOverflows] = useState(false);
  const hintId = useId();
  const scroll = useRef<HTMLDivElement>(null);
  const table = useRef<HTMLTableElement>(null);
  const start = single ? lessonTarget.index : expanded ? 0 : pageStart;
  const end = single ? start+1 : expanded ? extent : pageEnd;
  useEffect(() => {
    const viewport = scroll.current;
    if (!viewport || !table.current) return;
    const measure = () => setOverflows(viewport.scrollWidth > viewport.clientWidth + 1);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(viewport);
    observer.observe(table.current);
    return () => observer.disconnect();
  }, [tensor, fullPrecision]);
  if (!extent || tensor.shape.includes(0)) return <p>{label}为空。</p>;
  const paging = !single && extent > vectorPageSize;
  const rowLabel = (i: number) => {
    if (['key_token', 'query_token', 'token'].includes(axis)) return trace.tokens[i]?.display;
    if (axis === 'vocab') return vocabularyLabel(trace, i);
    return undefined;
  };
  const jump = (field: HTMLInputElement) => {
    const value = field.valueAsNumber;
    if (Number.isInteger(value) && value >= 0 && value < extent) onMove(pageKey, value);
    else field.value = String(start);
  };
  return <section className={styles.vectorTable} aria-label={label}>
    <div className={styles.tableTitle}><h4>{single ? `在记录里找到了「${lessonTarget.token}」` : label}</h4>
      {lesson && <button onClick={()=>{setShowNearby(!showNearby);setExpanded(false);}}>
        {single?'查看相邻候选':'只看课堂答案'}
      </button>}
      <label title="默认显示最多六位有效数字"><input type="checkbox" checked={fullPrecision}
        onChange={event => onPrecision(event.target.checked)}/> 完整数值</label>
      {paging && <button aria-expanded={expanded} onClick={() => setExpanded(value => !value)}>
        {expanded ? '恢复分页' : '展开全部维度'}</button>}</div>
    {overflows && <p id={hintId} className={styles.scrollHint}><MoveHorizontal size={13} aria-hidden="true" />左右滑动表格，查看全部列。</p>}
    <div className={styles.tableScroll} ref={scroll} data-virtual={end - start > 128 || undefined}
      role={overflows ? 'region' : undefined} aria-label={overflows ? '可横向滚动的向量数值表' : undefined}
      aria-describedby={overflows ? hintId : undefined} tabIndex={overflows ? 0 : undefined}>
      <table ref={table} aria-rowcount={end - start + 1} data-compare={before && delta && !fullPrecision ? true : undefined}><thead><tr>
        <th scope="col" title={axisLabel(axis)} aria-label={axisLabel(axis)}>{axisLabel(axis)}</th>
        {before && <th scope="col">{single?'候选分数':'运算前'}</th>}
        <th scope="col">{single ? '换算后的概率' : before ? '运算后' : '数值'}</th>{delta && !single && <th scope="col" aria-label="变化量（运算后减运算前）" title="运算后减运算前">变化量<span className={styles.deltaFormula}>（后 − 前）</span></th>}
      </tr></thead><tbody><ValueRows key={JSON.stringify([tensor.tensor_id, before?.tensor_id, delta?.tensor_id, fixed, start, end])}
        {...{tensor, before, fixed, start, end, onInspect, selected, fullPrecision, rowLabel, scroll}} delta={single ? undefined : delta} focusIndex={cursor[pageKey]}/></tbody></table>
    </div>
    {paging && <div className={styles.pager}>
      <small>第 {start}–{end - 1} 项</small>
      {!expanded && <><button aria-label={`${label}上一组`} disabled={start === 0} onClick={() => onMove(pageKey, start - 1)}><ChevronLeft size={14}/></button>
      <button aria-label={`${label}下一组`} disabled={end === extent} onClick={() => onMove(pageKey, end)}><ChevronRight size={14}/></button></>}
      <label>跳到索引 <input type="number" min={0} max={extent - 1} key={start} defaultValue={start}
        onBlur={event => jump(event.currentTarget)} onKeyDown={event => { if (event.key === 'Enter') jump(event.currentTarget); }}/></label>
    </div>}
    {onInspect && <p className={styles.note}><CornerDownRight size={12}/>点一个输出值，可查看{op.supports_provenance ? '它的计算过程' : '完整读数与运算规则'}。</p>}
    {single && <div className={styles.tryAgain}>
      <span>换你来试。只给「春生，」，你觉得它会接什么？</span>
      <button onClick={()=>{
        useAppStore.setState({promptText:'春生，'});
        const input=document.getElementById('inference-text');
        input?.focus({preventScroll:true});
        window.scrollTo(0,0);
      }}>把开头填到输入框</button>
    </div>}
  </section>;
}

function vocabularyLabel(trace: TraceSummary, id: number) {
  if (id === trace.next_token.sampled_token_id) return trace.next_token.sampled_token_text;
  return trace.tokens.find(token => token.id === id)?.display
    ?? trace.next_token.top_candidates.find(candidate => candidate.id === id)?.display;
}

type Precision = { fullPrecision: boolean; onPrecision: (value: boolean) => void };

function VectorInspection({ trace, op, slot, tensor, label, before, delta, cursor, onMove, selected, onInspect,
  initialVectorOpen = false, fullPrecision, onPrecision, closeInspect, toolbar }: VectorNavigation & Precision & {
  trace: TraceSummary; op: OpRecord; slot: string; tensor: TensorRef; label: string;
  before?: TensorRef; delta?: TensorRef; selected: number[] | null; onInspect?: (coord: number[]) => void;
  closeInspect?: () => void; initialVectorOpen?: boolean; toolbar?: ReactNode;
}) {
  const [expanded, setExpanded] = useState(initialVectorOpen || !!selected);
  const [otherWordId, setOtherWordId] = useState<number>();
  const tokenIndex = Math.min(cursor.token ?? 0, trace.tokens.length - 1);
  const rowAxis = tensor.axis_names.at(-2);
  const wordTable = rowAxis === 'vocab' && tensor.role === 'parameter' && op.op_type === 'embed_lookup';
  const position = wordTable ? {...cursor, vocab: otherWordId ?? trace.tokens[tokenIndex]?.id ?? 0} : cursor;
  const routed = routedPositions(tensor, op, trace);
  const { fixed, axis, pageKey } = vectorWindow(tensor, op, slot, position, routed);
  const row = fixed.at(-1) ?? 0;
  const planes = fixed.slice(0, -1);
  const inspectedCell = onInspect ? selected : null;
  useEffect(() => { if (inspectedCell) setExpanded(true); }, [inspectedCell]);

  function describe(name: string, index: number) {
    if (name === 'routed_token' && Array.isArray(routed)) {
      const original = routed[index];
      const text = trace.tokens[original]?.display;
      return text === undefined ? `专家内行 ${index + 1}` : `「${text}」· 原句第 ${original + 1} 个`;
    }
    if (['token', 'query_token', 'key_token'].includes(name)) {
      return trace.tokens[index]?.display ?? String(index);
    }
    if (name === 'vocab') return vocabularyLabel(trace, index) ?? String(index);
    return String(index);
  }
  function moveAxis(name: string, value: number) {
    if (wordTable && name === 'vocab') {
      const current = trace.tokens[tokenIndex]?.id;
      const index = current === value ? tokenIndex : trace.tokens.findIndex(token => token.id === value);
      setOtherWordId(index < 0 ? value : undefined);
      if (index >= 0 && index !== tokenIndex) onMove('token', index);
      return;
    }
    if (name === 'routed_token' && Array.isArray(routed)) onMove('token', routed[value]);
    onMove(coordinateKey(name, op, slot), value);
  }
  const expandedChange = (open: boolean) => {
    setExpanded(open);
    if (!open && selected) closeInspect?.();
  };
  const inspectLabel = before ? '这行的运算前后' : '这行向量的数值';
  const sampled = trace.next_token;
  const controls = tensor.shape.slice(0, -1).map((size, i) => {
    const name = tensor.axis_names[i], key = coordinateKey(name, op, slot);
    const isRow = i === tensor.shape.length - 2;
    const tokenAxis = ['token', 'query_token', 'key_token', 'routed_token'].includes(name);
    if (size <= 1 || (isRow && !tokenAxis)) return null;
    const caption = axisLabel(key === 'key_token' ? key : name);
    const value = fixed[i];
    return <label key={i}>{caption}
      {size <= 200 ? <select value={value} onChange={event => moveAxis(name, Number(event.target.value))}>
        {Array.from({length: size}, (_, j) => <option value={j} key={j}>{tokenAxis ? `第 ${j + 1} 个 · ${describe(name,j)}` : `第 ${j + 1} 个`}</option>)}
      </select> : <><input type="number" min={1} max={size} value={value + 1}
        onChange={event => {
          const n = event.currentTarget.valueAsNumber;
          if (Number.isInteger(n) && n >= 1 && n <= size) moveAxis(name, n - 1);
        }} />{tokenAxis && <span>{describe(name,value)}</span>}</>}
    </label>;
  });
  return <div className={styles.inspection}>
    <div className={styles.controls}>
      {toolbar}
      {controls}
      {wordTable && <label>句中的词元 <select value={otherWordId === undefined ? tokenIndex : ''}
        onChange={event => {setOtherWordId(undefined); onMove('token', Number(event.target.value));}}>
        <option disabled value="">词表中的其他行</option>
        {trace.tokens.map((item, i) => <option key={i} value={i}>第 {i + 1} 个 · {item.display}</option>)}
      </select></label>}
      {op.op_type === 'embed_lookup' && tensor.role !== 'parameter' && rowAxis === 'token' && trace.tokens[row] &&
        <small>「{trace.tokens[row].display}」的词元编号 {trace.tokens[row].id} 用来查嵌入表。</small>}
      {axis === 'vocab' && <button onClick={() => {
        if (tensor.axis_names.includes('token')) onMove('token', trace.tokens.length - 1);
        onMove(pageKey, sampled.sampled_token_id);
      }}>定位选中的词元「{sampled.sampled_token_text}」</button>}
    </div>
    <VectorMatrixMap tensor={tensor} fixedAxes={planes} title={rowAxis ? `${label} · ${axisLabel(rowAxis)} × ${axisLabel(axis)}` : label} row={row}
      selectedColumn={selected?.at(-1) ?? position[pageKey]}
      onSelectRow={next => { if (rowAxis) moveAxis(rowAxis, next); }}
      rowLabel={rowAxis ? i => describe(rowAxis,i) : undefined}
      columnLabel={i => describe(axis,i)}
      expanded={expanded} onExpandedChange={expandedChange}>
      <VectorTable {...{ tensor, before, delta, op, slot, cursor: position, onMove, onInspect,
        selected, fullPrecision, onPrecision, trace }} label={inspectLabel}/>
    </VectorMatrixMap>
  </div>;
}

type View = 'output' | 'input' | 'delta' | 'weight';
export function VectorLesson({trace, op, cursor, onMove, outputIndex, onOutputChange, onInspect, selected,
  initialVectorOpen = false, fullPrecision, onPrecision, closeInspect}: VectorNavigation & Precision & {
  trace: TraceSummary; op: OpRecord; outputIndex: number; onOutputChange: (slot: number) => void;
  onInspect: (coord: number[]) => void; selected: number[] | null; closeInspect: () => void; initialVectorOpen?: boolean;
}) {
  const [view, setView] = useState<View>('output');
  const [inputIndex, setInputIndex] = useState(0);
  const [weightIndex, setWeightIndex] = useState(0);
  const inSlot = op.inputs[inputIndex], outSlot = op.outputs[outputIndex], paramSlot = op.params[weightIndex];
  const input = inSlot && trace.tensors[inSlot.tensor_id], output = outSlot && trace.tensors[outSlot.tensor_id];
  const weight = paramSlot && trace.tensors[paramSlot.tensor_id];
  const paired = comparableVectorPair(op, input, output);
  const delta = paired && op.delta.delta_tensor_id ? trace.tensors[op.delta.delta_tensor_id] : undefined;
  useEffect(() => { if (selected) setView('output'); }, [selected]);
  const sides = [
    { key: 'input', name: '输入', tensor: input, slot: inSlot },
    { key: 'weight', name: '权重', tensor: weight, slot: paramSlot },
    { key: 'output', name: '输出', tensor: output, slot: outSlot },
    { key: 'delta', name: '变化量', tensor: delta, slot: outSlot },
  ] as const;
  const active = sides.find(side => side.key === view && side.tensor) ?? sides.find(side => side.tensor);
  if (!active?.tensor || !active.slot) return <p role="status">当前步骤没有可查看的张量。</p>;
  const viewingOutput = active.key === 'output';
  const toolbar = <>
      <div className={styles.sides} role="group" aria-label="选择要看的张量">{sides.map(side =>
        side.tensor && <button key={side.key} aria-pressed={side.key === active.key} onClick={() => {
          if (side.key !== active.key) {closeInspect(); setView(side.key);}
        }}>{side.name}</button>)}</div>
      {active.key === 'input' && <SlotPicker slots={op.inputs} index={inputIndex} onChange={setInputIndex} label="选择输入"/>}
      {active.key === 'weight' && <SlotPicker slots={op.params} index={weightIndex} onChange={setWeightIndex} label="选择权重"/>}
      {viewingOutput && <SlotPicker slots={op.outputs} index={outputIndex} onChange={onOutputChange} label="选择输出"/>}
  </>;
  return <section className={styles.lesson} aria-label="向量数值">
    <VectorInspection key={active.key + active.tensor.tensor_id} {...{trace, op, cursor, onMove, fullPrecision, onPrecision, closeInspect, toolbar}}
      tensor={active.tensor} slot={active.slot.slot} label={`${active.name}${active.tensor.shape.length === 1 ? '向量' : '矩阵'}`}
      before={viewingOutput && paired ? input : undefined} delta={viewingOutput && paired ? delta : undefined}
      selected={viewingOutput ? selected : null} onInspect={viewingOutput ? onInspect : undefined}
      initialVectorOpen={viewingOutput && initialVectorOpen}/>
  </section>;
}

/** Boundary inputs and trace-local weights use exactly the same row and axis mapping as operator outputs. */
export function GraphTensorValues({ tensor, label, trace, cursor, onMove, op, fullPrecision, onPrecision,
  initialVectorOpen = false }: VectorNavigation & Precision & {
  tensor: TensorRef; label: string; trace: TraceSummary; op: OpRecord; initialVectorOpen?: boolean;
}) {
  const slot = op.inputs.find(input => input.tensor_id === tensor.tensor_id)?.slot ?? 'out';
  return <section className="panel" aria-label={label + '的数值'}>
    <VectorInspection {...{ tensor, label, trace, cursor, onMove, op, slot, fullPrecision, onPrecision, initialVectorOpen }}
      selected={null}/>
  </section>;
}
