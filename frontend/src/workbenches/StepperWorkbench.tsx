/// <reference types="vite/client" />
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Layers, Pause, Play } from 'lucide-react';
import { OperationStage } from '../components/micro/OperationStage';
import { TrajectoryTracker } from '../components/inspector/TrajectoryTracker';
import { formatScalar } from '../components/common/ScalarFormat';
import { useAppStore } from '../store/useAppStore';
import type { OpRecord, TraceSummary } from '../types/api';
import styles from '../components/micro/StepperWorkbench.module.css';

const categoryNames = {
  All: '全部类别', MatMul: '矩阵乘法 (MatMul)', RMSNorm: '均方根归一化 (RMSNorm)',
  RoPE: '旋转位置编码 (RoPE)', Attention: '注意力 (Attention)', FFN: '前馈网络 (FFN)',
  MoE: '混合专家 (MoE)', Residual: '残差 (Residual)', Sampling: '采样 (Sampling)',
};
type Category = keyof typeof categoryNames;
const blockNames: Record<string, string> = {
  embedding: '词嵌入', input_layernorm: '输入归一化', self_attn: '注意力',
  residual_1: '注意力残差', post_attention_layernorm: '前馈前归一化',
  mlp: '前馈网络', mlp_moe: '混合专家网络', residual_2: '前馈残差',
  final_norm: '最终归一化', lm_head: '词表投影', sampling: '采样',
};
function groupName(op: OpRecord) {
  const block = blockNames[op.block] ?? op.block;
  return op.layer_idx === null ? block : `第 ${op.layer_idx} 层 · ${block}`;
}

export function filterTape(ops: OpRecord[], category: Category, query: string): OpRecord[] {
  const words = query.toLowerCase().trim().split(/\s+/).filter(Boolean);
  return ops.filter(op => {
    const family = op.op_type.split('.')[0];
    const matches: Record<Category, boolean> = {
      All: true, MatMul: op.category === 'matmul', RMSNorm: op.category === 'rmsnorm',
      RoPE: op.category === 'rope', Attention: family === 'attn', FFN: family === 'ffn' || op.op_type.startsWith('moe.expert.'),
      MoE: family === 'moe', Residual: family === 'residual', Sampling: family === 'sampling',
    };
    const searchable = [op.op_index, op.op_id, op.op_type, op.display_name, op.category, op.parent_group, groupName(op)].join(' ').toLowerCase();
    return matches[category] && words.every(word => searchable.includes(word));
  });
}

/** Both directions follow trace order, including an offset from a filtered-out selection. */
export function tapeNeighbor(visible: OpRecord[], current: OpRecord, direction: -1 | 1, byLayer = false) {
  const candidates = visible.filter(op => direction * (op.op_index - current.op_index) > 0);
  if (!byLayer) return direction === 1 ? candidates[0] : candidates.at(-1);
  const otherLayers = candidates.filter(op => op.layer_idx !== null && op.layer_idx !== current.layer_idx);
  const nearest = direction === 1 ? otherLayers[0] : otherLayers.at(-1);
  return nearest && visible.find(op => op.layer_idx === nearest.layer_idx);
}

function TraceStepper({trace}: {trace: TraceSummary}) {
  const selectedId = useAppStore(state => state.selectedOpId);
  const selectOp = useAppStore(state => state.selectOp);
  const [category, setCategory] = useState<Category>('All');
  const [query, setQuery] = useState('');
  const [playing, setPlaying] = useState(false);
  const [intervalMs, setIntervalMs] = useState(1000);
  const [showTrajectory, setShowTrajectory] = useState(false);
  const tape = useRef<HTMLDivElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const currentRow = useRef<HTMLButtonElement>(null);
  const current = trace.ops.find(op => op.op_id === selectedId) ?? trace.ops[0];
  const visible = useMemo(() => filterTape(trace.ops, category, query), [trace.ops, category, query]);
  const groups = useMemo(() => {
    const sections: {label: string; ops: OpRecord[]}[] = [];
    for (const op of visible) {
      const label = groupName(op);
      if (sections.at(-1)?.label !== label) sections.push({label, ops: []});
      sections[sections.length - 1].ops.push(op);
    }
    return sections;
  }, [visible]);

  const previous = tapeNeighbor(visible, current, -1);
  const next = tapeNeighbor(visible, current, 1);
  const previousLayer = tapeNeighbor(visible, current, -1, true);
  const nextLayer = tapeNeighbor(visible, current, 1, true);
  const choose = useCallback((op?: OpRecord) => {
    setPlaying(false);
    if (op) selectOp(op.op_id);
  }, [selectOp]);

  useEffect(() => {
    if (selectedId !== current.op_id) selectOp(current.op_id);
  }, [selectedId, current, selectOp]);
  useEffect(() => {
    if (!playing) return;
    if (!next) { setPlaying(false); return; }
    const timer = window.setTimeout(() => selectOp(next.op_id), intervalMs);
    return () => window.clearTimeout(timer);
  }, [playing, next, intervalMs, selectOp]);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.defaultPrevented || event.isComposing || event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
      const target = event.target;
      if (target instanceof HTMLElement && (target.isContentEditable || target.closest('input, textarea, select, [role="slider"], [role="textbox"]'))) return;
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      event.preventDefault();
      choose(event.key === 'ArrowLeft' ? previous : next);
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [previous, next, choose]);
  useEffect(() => {
    const host = tape.current;
    if (!host || !currentRow.current) return;
    const row = currentRow.current.getBoundingClientRect(), area = host.getBoundingClientRect();
    if (row.bottom > area.bottom) host.scrollTop += row.bottom - area.bottom;
    else if (row.top < area.top) host.scrollTop -= area.top - row.top;
  }, [current, visible]);

  function applyFilter(value: Category, text: string) {
    setCategory(value);
    setQuery(text);
    const matches = filterTape(trace.ops, value, text);
    choose(matches.some(op => op.op_id === current.op_id) ? undefined : matches[0]);
  }

  const selectCheckpoint = useCallback((opId: string) => {
    if (!visible.some(op => op.op_id === opId)) {
      setQuery('');
      setCategory('All');
    }
    setPlaying(false);
    selectOp(opId);
    stage.current?.scrollIntoView({block: 'start'});
  }, [visible, selectOp]);

  return <section className={styles.workbench} aria-label="逐运算单步执行机">
    <div className={styles.heading}>
      <div><small>工作台 02</small><h1>逐运算单步执行机</h1></div>
      <div className={styles.progress}><code>{current.op_id}</code><span>{current.op_index + 1} / {trace.ops.length} 步</span></div>
    </div>
    <div className={styles.transport} role="group" aria-label="执行磁带播放控制">
      <button disabled={!previous} onClick={() => choose(previous)}><ChevronLeft size={15}/> 上一步</button>
      <button disabled={!next} onClick={() => choose(next)}>下一步 <ChevronRight size={15}/></button>
      <button className="primary" aria-pressed={playing} disabled={!next && !playing} onClick={() => setPlaying(value => !value)}>
        {playing ? <Pause size={14}/> : <Play size={14}/>} {playing ? '暂停' : '自动播放'}
      </button>
      <label>步间隔 <select value={intervalMs} onChange={event => setIntervalMs(Number(event.target.value))}>
        {[400, 1000, 2000].map(ms => <option key={ms} value={ms}>{ms / 1000} 秒</option>)}
      </select></label>
      <button disabled={!previousLayer} onClick={() => choose(previousLayer)}>上一层</button>
      <button disabled={!nextLayer} onClick={() => choose(nextLayer)}>下一层</button>
      <small>← / → 单步切换</small>
    </div>
    <div className={styles.layout}>
      <aside className={styles.tape}>
        <div className={styles.tapeControls}><h2>执行磁带 <small>Execution Tape</small></h2>
          <input aria-label="搜索执行磁带" type="search" placeholder="搜索算子名称或编号" value={query} onChange={event => applyFilter(category, event.target.value)}/>
          <select aria-label="算子类别" value={category} onChange={event => applyFilter(event.target.value as Category, query)}>
            {Object.entries(categoryNames).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
          </select>
          <small>{visible.length} / {trace.ops.length} 个算子</small>
        </div>
        <div className={styles.tapeRows} ref={tape}>
          {groups.map(group => <section key={group.ops[0].op_id}>
            <h3 className={styles.group}>{group.label}</h3>
            {group.ops.map(op => {
              const selected = op.op_id === current.op_id;
              const shapes = op.outputs.map(slot => trace.tensors[slot.tensor_id]?.shape.join('×') ?? '—');
              return <button key={op.op_id} ref={selected ? currentRow : undefined} className={styles.opRow} aria-pressed={selected} onClick={() => choose(op)}>
                <span><code>{op.op_id}</code><small title={op.duration_ms + ' ms'}>{formatScalar(op.duration_ms, 3)} ms</small></span>
                <strong>{op.display_name}</strong>
                <small>#{op.op_index} · {op.layer_idx === null ? '全局' : `层 ${op.layer_idx}`} · {shapes.join(' / ')}</small>
                {op.delta.comparable && <small className={styles.delta}>Δ L2 {formatScalar(op.delta.l2_diff, 4)}</small>}
              </button>;
            })}
          </section>)}
          {!visible.length && <p className="empty">没有匹配的算子。<button onClick={() => applyFilter('All', '')}>清除筛选</button></p>}
        </div>
      </aside>
      <div className={styles.stage} ref={stage} onPointerDownCapture={() => setPlaying(false)}>
        <OperationStage key={current.op_id} trace={trace} op={current}/>
        <section className="panel">
          <button className={styles.trajectoryToggle} aria-expanded={showTrajectory} onClick={() => setShowTrajectory(value => !value)}>
            <Layers size={17}/> 跨层维度轨迹 <small>Trajectory</small><span>{showTrajectory ? '收起' : '展开'}</span>
          </button>
          {showTrajectory && <TrajectoryTracker trace={trace} onSelectOp={selectCheckpoint}/>}
        </section>
      </div>
    </div>
  </section>;
}

export default function StepperWorkbench() {
  const trace = useAppStore(state => state.activeTrace);
  const loading = useAppStore(state => state.loadingTrace);
  if (!trace?.ops.length) return <section className="placeholder panel"><h1>逐运算单步执行机</h1>
    <p>{loading ? '正在记录前向追踪…' : '运行一次前向追踪，即可逐步查看每个算子的输入、输出与标量算式。'}</p></section>;
  return <TraceStepper key={trace.trace_id} trace={trace}/>;
}
