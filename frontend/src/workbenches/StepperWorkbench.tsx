/// <reference types="vite/client" />
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Box, ChevronDown, ChevronLeft, ChevronRight, List, Pause, Play, Route, Waypoints } from 'lucide-react';
import { GraphBreadcrumbs, LessonGraph } from '../components/common/LessonGraph';
import { SectionPrincipleStrip } from '../components/common/PrincipleCard';
import { OperationFormula } from '../components/common/OperationFormula';
import { SECTION_GUIDES } from '../content/principleGuides';
import { buildInferenceTree, inferenceDiagram, type GraphTarget } from '../components/micro/inferenceGraph';
import { GraphTensorValues } from '../components/micro/VectorLesson';
import { OperationStage } from '../components/micro/OperationStage';
import { InferenceLayerNetwork } from '../components/micro/InferenceLayerNetwork';
import { layerVectors, type LayerPoint } from '../components/micro/layerNetwork';
import { axisIndex, checkpointCursor, outputCursor, type VectorCursor } from '../components/micro/vectorSlice';
import { replayCoord, replayPeers } from '../components/micro/replay/replayData';
import { attentionSequence } from '../components/micro/replay/replayScenes';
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
const ReplayStage = lazy(() => import('../components/micro/replay/ReplayStage'));
const StructureExplorer = lazy(() => import('../components/macro/StructureExplorer'));
const attentionLabels: Record<string, string> = {
  'attn.qk_matmul': '打分', 'attn.qk_scale': '缩放', 'attn.causal_mask': '遮住未来',
  'attn.softmax_max': '取最大值', 'attn.softmax_exp': '求指数', 'attn.softmax_prob': '转成概率',
  'attn.pv_matmul': '加权求和',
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
  return op.layer_idx === null ? block : `第 ${op.layer_idx + 1} 层 · ${block}`;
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
    const searchable = [op.op_index + 1, `#${op.op_index + 1}`,  op.op_id, op.op_type, op.display_name, op.category, op.parent_group, groupName(op)].join(' ').toLowerCase();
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
  const tree = useMemo(() => buildInferenceTree(trace), [trace]);
  const entry = useAppStore.getState().stepperEntryOpId;
  const [structureView, setStructureView] = useState(!entry);
  const [structureEntry, setStructureEntry] = useState<string>();
  const [scopeId, setScopeId] = useState(() => entry && tree.paths.has(entry) ? entry : tree.root.id);
  type Reading = Exclude<GraphTarget, {kind: 'group' | 'values'}> |
    {kind: 'values'; slot: number; initialCoord?: number[]; initialVectorOpen?: boolean};
  const [reading, setReading] = useState<Reading | null>(() => entry && tree.paths.has(entry)
    ? {kind: 'values', slot: 0, initialVectorOpen: !!useAppStore.getState().selectedCoord} : null);
  const [selectedNode, setSelectedNode] = useState<string>();
  const path = tree.paths.get(scopeId)!;
  const scope = path[path.length - 1];
  const diagram = useMemo(() => inferenceDiagram(tree, scope), [tree, scope]);
  const network = useMemo(() => layerVectors(scope, trace), [scope, trace]);
  const firstNetwork = useMemo(() => {
    const first = trace.ops.find(op => op.layer_idx !== null);
    const layer = first && tree.paths.get('layer:' + first.layer_idx)?.at(-1);
    return layer && layerVectors(layer, trace);
  }, [tree, trace]);
  const [layerPoint, setLayerPoint] = useState<LayerPoint>('head');
  const [flowLayer, setFlowLayer] = useState<string>();
  const [category, setCategory] = useState<Category>('All');
  const [query, setQuery] = useState('');
  const [playing, setPlaying] = useState(false);
  const [replay, setReplay] = useState(false);
  const [readyOp, setReadyOp] = useState<string | null>(null);
  const [attentionLayer, setAttentionLayer] = useState<number | null>(null);
  const outputSlots = useRef(new Map<string, number>());
  const pause = useCallback(() => setPlaying(false), []);
  const [intervalMs, setIntervalMs] = useState(1000);
  const [showTrajectory, setShowTrajectory] = useState(false);
  const [showTape, setShowTape] = useState(false);
  const [cursor, setCursor] = useState<VectorCursor>(() => {
    const op = entry ? trace.ops.find(item => item.op_id === entry) : undefined;
    const coord = useAppStore.getState().selectedCoord;
    const out = op?.outputs[0];
    return op && out && coord ? outputCursor(trace.tensors[out.tensor_id], op, out.slot, coord) : {};
  });
  const [fullPrecision, setFullPrecision] = useState(false);
  const tape = useRef<HTMLDivElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const replayEntered = useRef(false);
  const replayVisible = replay && !!reading && !showTrajectory && !structureView;
  useEffect(() => {
    if (!replayVisible) replayEntered.current = false;
  }, [replayVisible]);
  const handleReplayReady = useCallback((id: string | null) => {
    setReadyOp(id);
    if (!id || replayEntered.current) return;
    replayEntered.current = true;
    // The lazily loaded canvas now occupies its final height. Keep subsequent
    // step changes still, including while reading the table below the scene.
    requestAnimationFrame(() => stage.current?.scrollIntoView({block: 'start'}));
  }, []);
  const currentRow = useRef<HTMLButtonElement>(null);
  const current = trace.ops.find(op => op.op_id === selectedId) ?? trace.ops[0];
  const routed = current.attributes.routed_tokens;
  const trackerToken = Array.isArray(routed) && routed.length
    ? routed[axisIndex('routed_token', routed.length, current, current.outputs[0].slot, cursor)]
    : cursor.token ?? (network && !reading && flowLayer !== scope.id ? trace.tokens.length - 1 : 0);
  const visible = useMemo(() => filterTape(trace.ops, category, query).filter(op => attentionLayer === null ||
    (op.layer_idx === attentionLayer && attentionSequence.some(kind => kind === op.op_type))), [trace.ops, category, query, attentionLayer]);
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
  const openValues = useCallback((op: OpRecord, initialVectorOpen = false) => {
    setStructureView(false);
    selectOp(op.op_id);
    setScopeId(op.op_id);
    setReading({kind: 'values', slot: outputSlots.current.get(op.op_id) ?? 0, initialVectorOpen});
    setSelectedNode('compute');
  }, [selectOp]);
  useEffect(() => {
    if (reading || scope !== tree.root) window.dispatchEvent(new Event('glassbox:inspect-operation'));
  }, [reading, scope, tree]);

  const guide = [
    {kind: 'embed_lookup', title: '看词变向量'},
    {kind: 'attn.qk_matmul', title: '看注意力找线索'},
    {kind: 'lm_head.proj', title: '看词表打分选字'},
  ];
  function openGuide(kind: string) {
    const op = trace.ops.find(item => item.op_type === kind);
    if (!op) return;
    setCategory('All'); setQuery(''); setPlaying(false); setShowTape(false); setShowTrajectory(false);
    setReplay(false); setAttentionLayer(null);
    const last = Math.max(0, trace.tokens.length - 1);
    const vocab = trace.next_token.sampled_token_id;
    setCursor({token: last, head: 0, 'page:key_token': 0, 'page:vocab': vocab});
    openValues(op);
    if (kind === 'attn.qk_matmul' && op.supports_provenance) {
      setReading({kind: 'values', slot: 0, initialCoord: [0, last, 0], initialVectorOpen: true});
    }
    requestAnimationFrame(() => stage.current?.scrollIntoView({block: 'start'}));
  }
  const choose = useCallback((op?: OpRecord) => {
    setPlaying(false);
    if (op) openValues(op);
  }, [openValues]);

  const slot = reading?.kind === 'values' && current.outputs[reading.slot] ? reading.slot : 0;
  const binding = current.outputs[slot];
  function selectSlot(index: number) {
    pause();
    outputSlots.current.set(current.op_id, index);
    const out = current.outputs[index];
    useAppStore.setState({selectedOpId: current.op_id, selectedTensorId: out.tensor_id,
      selectedCoord: replayCoord(trace.tensors[out.tensor_id], current, out.slot, cursor), selectedParamName: null});
    setReading(old => old?.kind === 'values' ? {...old, slot: index, initialCoord: undefined} : old);
  }
  function setReplayCoord(coord: number[]) {
    pause();
    const changes = outputCursor(trace.tensors[binding.tensor_id], current, binding.slot, coord);
    setCursor(previous => ({...previous, ...changes}));
    useAppStore.setState({selectedTensorId: binding.tensor_id, selectedCoord: coord, selectedOpId: current.op_id});
  }
  function startAttentionReplay() {
    const step = trace.ops.find(op => op.op_type === attentionSequence[0] && op.layer_idx === current.layer_idx)
      ?? trace.ops.find(op => op.op_type === attentionSequence[0]);
    if (!step) return;
    const middle = Math.floor((trace.tokens.length - 1) / 2);
    setCursor(old => ({...old, token: old.token ?? middle, head: old.head ?? 0, 'page:key_token': old['page:key_token'] ?? middle}));
    setAttentionLayer(step.layer_idx);
    setCategory('All'); setQuery('');
    setShowTrajectory(false); setShowTape(false); pause();
    setReplay(true); openValues(step);
  }
  function showTwoDimensions(inspect: boolean) {
    pause(); setReplay(false);
    setReading({kind: 'values', slot, initialVectorOpen: true,
      initialCoord: inspect ? replayCoord(trace.tensors[binding.tensor_id],current,binding.slot,cursor) : undefined});
  }

  function openStructure(focusCurrent: boolean) {
    pause(); setReplay(false); setShowTape(false); setShowTrajectory(false); setAttentionLayer(null);
    setStructureEntry(focusCurrent ? current.op_id : undefined);
    setStructureView(true);
  }
  const selectStructureOp = useCallback((id: string, tensorId?: string, coord?: number[]) => {
    const op = trace.ops.find(item => item.op_id === id);
    if (!op) return;
    const tensor = tensorId ? trace.tensors[tensorId] : undefined;
    const headAxis = tensor?.axis_names.indexOf('head') ?? -1;
    const head = headAxis >= 0 ? coord?.[headAxis] : undefined;
    if (head !== undefined) setCursor(old => old.head === head ? old : {...old,head});
    useAppStore.setState({selectedOpId:id, selectedTensorId:tensorId ?? op.outputs[0]?.tensor_id ?? null,
      selectedCoord:coord ?? null, selectedParamName:null});
  }, [trace]);
  function inspectStructureOp(id: string, coord?: number[], numeric = false) {
    const op = trace.ops.find(item => item.op_id === id);
    if (!op) return;
    pause(); setCategory('All'); setQuery(''); setAttentionLayer(null); setReplay(numeric);
    outputSlots.current.set(id, 0);
    openValues(op, true);
    const binding = op.outputs[0];
    if (coord && binding) {
      setCursor(old => ({...old,...outputCursor(trace.tensors[binding.tensor_id],op,binding.slot,coord)}));
      selectStructureOp(id, binding.tensor_id, coord);
    }
    requestAnimationFrame(() => {
      stage.current?.focus({preventScroll: true});
      if (!numeric) stage.current?.scrollIntoView({block: 'start'});
    });
  }

  useEffect(() => {
    if (selectedId !== current.op_id) selectOp(current.op_id);
  }, [selectedId, current, selectOp]);
  useEffect(() => {
    if (!playing) return;
    if (!next) { setPlaying(false); return; }
    if (replay && readyOp !== current.op_id) return;
    const timer = window.setTimeout(() => openValues(next), intervalMs);
    return () => window.clearTimeout(timer);
  }, [playing, next, intervalMs, openValues, replay, readyOp, current.op_id]);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (structureView || reading?.kind !== 'values' || showTrajectory || event.defaultPrevented || event.isComposing || event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return;
      const target = event.target;
      if (target instanceof HTMLElement && (target.isContentEditable || target.closest('dialog, input, textarea, select, [role="slider"], [role="textbox"]'))) return;
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      event.preventDefault();
      choose(event.key === 'ArrowLeft' ? previous : next);
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [previous, next, choose, showTrajectory, reading, structureView]);
  useEffect(() => {
    const host = tape.current;
    if (!host || !currentRow.current) return;
    const row = currentRow.current.getBoundingClientRect(), area = host.getBoundingClientRect();
    if (row.bottom > area.bottom) host.scrollTop += row.bottom - area.bottom;
    else if (row.top < area.top) host.scrollTop -= area.top - row.top;
  }, [current, visible, showTape]);

  function applyFilter(value: Category, text: string) {
    setAttentionLayer(null);
    setCategory(value);
    setQuery(text);
    const matches = filterTape(trace.ops, value, text);
    choose(matches.some(op => op.op_id === current.op_id) ? undefined : matches[0]);
  }

  const selectCheckpoint = useCallback((opId: string, tokenIndex: number, dim?: number) => {
    const op = trace.ops.find(item => item.op_id === opId);
    if (!op) return;
    setCursor(previous => checkpointCursor(previous, op, tokenIndex, dim));
    if (!visible.some(op => op.op_id === opId)) {
      setQuery('');
      setCategory('All');
    }
    setPlaying(false); setAttentionLayer(null); setReplay(false);
    openValues(op, dim !== undefined);
    setShowTrajectory(false);
    requestAnimationFrame(() => stage.current?.scrollIntoView({block: 'start'}));
  }, [visible, openValues, trace]);

  function openNode(id: string) {
    const target = diagram.targets.get(id);
    if (!target) return;
    setPlaying(false);
    setShowTape(false);
    if (target.kind === 'group') {
      const child = tree.paths.get(target.id)!.at(-1)!;
      selectOp(child.ops[0].op_id);
      setScopeId(child.id);
      setFlowLayer(undefined);
      setReading(null);
      setSelectedNode(undefined);
    } else {
      const op = scope.ops[0];
      const tensorId = target.kind === 'tensor' ? target.tensor.tensor_id : op.outputs[target.slot]?.tensor_id;
      useAppStore.setState({
        selectedOpId: op.op_id, selectedTensorId: tensorId ?? null, selectedCoord: null,
        selectedParamName: op.params.find(binding => binding.tensor_id === tensorId)?.param_name ?? null,
      });
      setReading(target);
      setSelectedNode(id);
      requestAnimationFrame(() => stage.current?.focus({preventScroll: true}));
    }
  }
  function openFirstNetwork(token: number) {
    if (!firstNetwork) return;
    setStructureView(false);
    setPlaying(false); setAttentionLayer(null); setReplay(false);
    setShowTape(false);
    setShowTrajectory(false);
    setFlowLayer(undefined);
    setReading(null);
    setScopeId('layer:' + firstNetwork.layerIndex);
    setLayerPoint('head');
    setCursor(previous => ({...previous, token, head: Math.min(firstNetwork.heads - 1, previous.head ?? 0)}));
    requestAnimationFrame(() => stage.current?.scrollIntoView({block: 'nearest'}));
  }
  function goBack(index: number) {
    setStructureView(false);
    setPlaying(false); setAttentionLayer(null); setReplay(false);
    setShowTape(false);
    setReading(null);
    setScopeId(path[index].id);
    setFlowLayer(undefined);
    setSelectedNode(path[index + 1]?.id ?? selectedNode);
  }
  const crumbs = path.map((group, index) => ({
    label: group.label, onClick: index < path.length - 1 || reading ? () => goBack(index) : undefined,
  }));
  if (reading) crumbs.push({label: reading.kind === 'values' ? '运算数值' : reading.label, onClick: undefined});
  const scopeTitle = scope === tree.root ? '推理流程图' : scope.label + '的计算过程';
  const description = scope === tree.root
    ? `从词嵌入到采样，共 ${trace.ops.length} 次运算。点击节点，沿着箭头查看下一层。`
    : scope.children.length ? `这里包含 ${scope.ops.length} 次运算。箭头表示前一步的张量被哪一步使用。` : scope.ops[0].zh_explain;
  const atOverview = scope === tree.root && !reading && !structureView;
  const guideStops = guide.map(({kind, title}, i) =>
    <button key={kind} disabled={!trace.ops.some(item => item.op_type === kind)}
      aria-pressed={!!reading && current.op_type === kind} onClick={event => {
        const menu = event.currentTarget.closest('details');
        if (menu) menu.open = false;
        openGuide(kind);
      }}><span>{i + 1}</span>{title}</button>);

  return <section className={styles.workbench} aria-label="推理步骤" data-compact-lesson={!structureView && !showTrajectory && !atOverview || undefined}>
    <div className={styles.heading}>
      <div className={styles.views} role="group" aria-label="观察方式">
        <button aria-pressed={structureView && !showTrajectory} onClick={() => openStructure(!!reading && !showTrajectory)}><Box size={16}/>模型结构 3D</button>
        {firstNetwork && atOverview && !showTrajectory && <button className={styles.mobileNetwork}
          onClick={() => openFirstNetwork(cursor.token ?? trace.tokens.length - 1)}>打开第 {firstNetwork.layerIndex + 1} 层网络</button>}
        <button className={firstNetwork && atOverview && !showTrajectory ? styles.overviewTab : undefined}
          aria-pressed={!structureView && !showTrajectory && !replay} onClick={() => { setShowTrajectory(false); goBack(0); }}><Waypoints size={15}/> 二维推理图</button>
        <button aria-pressed={showTrajectory} onClick={() => { setStructureView(false); setPlaying(false); setShowTape(false); setShowTrajectory(true); }}><Route size={15}/> 追踪一个词元</button>
      </div>
      {!showTrajectory && <div className={styles.browse}>
        {!atOverview && <details className={styles.guideMenu}><summary aria-label="新手导览" title="新手导览"><BookOpen size={16}/><span>新手导览</span><ChevronDown size={13}/></summary>
          <div className={styles.guide} role="group" aria-label="新手三步导览">{guideStops}
            {trace.ops.some(op => op.op_type === attentionSequence[0]) && <button onClick={event => {
              event.currentTarget.closest('details')!.open = false;
              startAttentionReplay();
            }}>注意力七步 · 逐格读数</button>}
          </div>
        </details>}
        <button aria-label="步骤目录" title="步骤目录" aria-expanded={showTape} aria-controls="operation-tape" onClick={() => {
        if (showTape) { setCategory('All'); setQuery(''); }
        if (structureView) {setStructureView(false); openValues(current);}
        setPlaying(false); setShowTape(!showTape);
      }}><List size={16}/><span>步骤目录</span></button></div>}
    </div>
    {structureView ? <Suspense fallback={<p role="status">正在打开整机结构…</p>}>
      <StructureExplorer trace={trace} selectedOpId={selectedId} entryOpId={structureEntry} headIndex={cursor.head}
        tokenIndex={cursor.token} onSelect={selectStructureOp} onInspect={inspectStructureOp}
        onNumeric={(id,coord) => inspectStructureOp(id,coord,true)} />
    </Suspense> : showTrajectory ? <>
      <SectionPrincipleStrip guide={SECTION_GUIDES.stepper_trajectory} defaultOpen={false} />
      <TrajectoryTracker trace={trace} onSelectOp={selectCheckpoint} initialToken={trackerToken}
        onTokenChange={token => setCursor(previous => ({...previous, token}))}
        networkEntry={firstNetwork && {layerNumber: firstNetwork.layerIndex + 1, open: openFirstNetwork}}/>
    </> : <>
    {atOverview && <>
      <SectionPrincipleStrip guide={SECTION_GUIDES.stepper_2d} defaultOpen={false} />
      <div className={styles.guide} role="group" aria-label="新手三步导览">
        <strong>新手 3 步导览</strong>{guideStops}
        {trace.ops.some(op => op.op_type === attentionSequence[0]) && <button onClick={startAttentionReplay}>注意力七步 · 逐格读数</button>}
      </div>
    </>}
    <div className={styles.layout}>
      {showTape && <aside className={styles.tape} id="operation-tape">
        <div className={styles.tapeControls}>
          <input aria-label="搜索执行磁带" type="search" placeholder="搜索算子名称或编号" value={query} onChange={event => applyFilter(category, event.target.value)}/>
          <select aria-label="算子类别" value={category} onChange={event => applyFilter(event.target.value as Category, query)}>
            {Object.entries(categoryNames).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
          </select>
          <small>{visible.length} / {trace.ops.length} 个算子</small>
          <button disabled={!previousLayer} onClick={() => choose(previousLayer)}>上一层</button>
          <button disabled={!nextLayer} onClick={() => choose(nextLayer)}>下一层</button>
        </div>
        <div className={styles.tapeRows} ref={tape}>
          {groups.map(group => <section key={group.ops[0].op_id}>
            <h3 className={styles.group}>{group.label}</h3>
            {group.ops.map(op => {
              const selected = op.op_id === current.op_id;
              const shapes = op.outputs.map(slot => trace.tensors[slot.tensor_id]?.shape.join('×') ?? '—');
              return <button key={op.op_id} ref={selected ? currentRow : undefined} className={styles.opRow} aria-pressed={selected} onClick={() => { choose(op); setShowTape(false); }}>
                <span><code title={op.op_id}>第 {op.op_index + 1} 步</code><small title={op.duration_ms + ' ms'}>{formatScalar(op.duration_ms, 3)} ms</small></span>
                <strong>{op.display_name}</strong>
                <small>{op.layer_idx === null ? '全局' : `第 ${op.layer_idx + 1} 层`} · {shapes.join(' / ')}</small>
                {op.delta.comparable && <small className={styles.delta} title="这一步前后向量的整体变化幅度（L2 欧氏距离）">Δ L2 {formatScalar(op.delta.l2_diff, 4)}</small>}
              </button>;
            })}
          </section>)}
          {!visible.length && <p className="empty">没有匹配的算子。<button onClick={() => applyFilter('All', '')}>清除筛选</button></p>}
        </div>
      </aside>}
      <div className={styles.stage} ref={stage} tabIndex={-1}>
        {!visible.length ? null : reading ? <>
          <GraphBreadcrumbs items={crumbs}/>
          {reading.kind === 'values' ? <>
            {current.op_type === 'lm_head.proj' && trace.ops.some(op => op.op_type === 'sampling.final_probs') && <div className={styles.lessonNote}>
              这里显示原始分数。下一阶段会按本次设置处理这些分数，再换算成概率。
              <button onClick={() => openGuide('sampling.final_probs')}>看「{trace.next_token.sampled_token_text}」的最终概率 →</button>
            </div>}
            <div className={styles.transport} role="group" aria-label="执行磁带播放控制">
              <div className={styles.progress}><strong>第 {current.op_index + 1} / {trace.ops.length} 步</strong><span>{groupName(current)}</span></div>
              <button aria-pressed={!replay} onClick={() => replay && showTwoDimensions(true)}>二维</button>
              <button onClick={() => openStructure(true)}>在整机中定位</button>
              <button aria-pressed={replay} onClick={() => {pause(); setReplay(true);}}>逐格数值回放</button>
              <button disabled={!previous} onClick={() => choose(previous)}><ChevronLeft size={15}/> 上一步</button>
              <button disabled={!next} onClick={() => choose(next)}>下一步 <ChevronRight size={15}/></button>
              <button aria-pressed={playing} disabled={!next && !playing} onClick={() => setPlaying(value => !value)}>
                {playing ? <Pause size={14}/> : <Play size={14}/>} {playing ? '暂停' : '自动播放'}
              </button>
              {(playing || replay) && <label>步间隔 <select value={intervalMs} onChange={event => setIntervalMs(Number(event.target.value))}>
                {[400, 1000, 2000].map(ms => <option key={ms} value={ms}>{ms / 1000} 秒</option>)}
              </select></label>}
            </div>
            <details className={styles.formula}>
              <summary>这一步的公式与符号 <span>{current.display_name.split(' (')[0]}</span></summary>
              <OperationFormula op={current} trace={trace}/>
            </details>
            {replay && <div className={styles.replayRoute}>
              {attentionLayer !== null ? <><strong>注意力七步</strong>
                <div className={styles.sequence} role="group" aria-label="注意力七步">
                  {visible.map((item,i)=><button key={item.op_id} aria-pressed={item.op_id === current.op_id}
                    title={item.display_name} onClick={()=>choose(item)}>
                    <span>{i+1}</span>{attentionLabels[item.op_type] ?? item.display_name}
                  </button>)}
                </div>
                <button onClick={() => { pause(); setAttentionLayer(null); }}>返回完整记录</button></> :
                <button onClick={startAttentionReplay}>注意力七步</button>}
            </div>}
            <div onPointerDownCapture={() => setPlaying(false)}>
              {replay ? <Suspense fallback={<p role="status">正在打开 3D 回放…</p>}>
                <ReplayStage trace={trace} op={current} slot={slot} cursor={cursor} onSlot={selectSlot}
                  onCoord={setReplayCoord} onReady={handleReplayReady} onPause={pause} onFallback={() => showTwoDimensions(false)}
                  onLayer={layer => {
                    const target = replayPeers(trace.ops, current).find(op => op.layer_idx === layer);
                    if (!target) return;
                    if (attentionLayer !== null) setAttentionLayer(layer);
                    if (!visible.some(op => op.op_id === target.op_id)) {setQuery(''); setCategory('All');}
                    choose(target);
                  }}/>
              </Suspense> : <OperationStage key={current.op_id} trace={trace} op={current} cursor={cursor} initialOutput={slot}
                initialCoord={reading.initialCoord} initialVectorOpen={reading.initialVectorOpen}
                fullPrecision={fullPrecision} onPrecision={setFullPrecision}
                onOutputSlotChange={selectSlot} onMove={(axis, value) => setCursor(previous => ({...previous, [axis]: value}))}/>}
            </div>
          </> : <GraphTensorValues key={reading.tensor.tensor_id} tensor={reading.tensor} label={reading.label}
            trace={trace} op={scope.ops[0]} cursor={cursor} fullPrecision={fullPrecision} onPrecision={setFullPrecision}
            onMove={(axis, value) => setCursor(previous => ({...previous, [axis]: value}))}/>}
        </> : network && flowLayer !== scope.id ? <InferenceLayerNetwork key={scope.id}
          network={network} trace={trace} onInspect={inspectStructureOp} crumbs={crumbs} point={layerPoint}
          token={Math.min(trace.tokens.length - 1, cursor.token ?? trace.tokens.length - 1)}
          head={Math.min(network.heads - 1, cursor.head ?? 0)}
          onSelect={(point, token, head) => {
            setLayerPoint(point); setCursor(previous => ({...previous, token, head}));
          }}
          onOpenGraph={() => {
            setCursor(previous => ({...previous, token: previous.token ?? trace.tokens.length - 1}));
            setFlowLayer(scope.id);
          }}
          onOpenGroup={id => {
            setCursor(previous => ({...previous, token: previous.token ?? trace.tokens.length - 1}));
            openNode(id);
          }} /> : <>
            {network && <button className={styles.backToNetwork} onClick={() => setFlowLayer(undefined)}>← 返回本层网络图</button>}
            <LessonGraph title={scopeTitle} description={description} crumbs={crumbs}
              nodes={diagram.nodes} edges={diagram.edges} onOpen={openNode} selectedId={selectedNode}/>
          </>}
      </div>
    </div></>}
  </section>;
}

export default function StepperWorkbench() {
  const trace = useAppStore(state => state.activeTrace);
  const loading = useAppStore(state => state.loadingTrace);
  const modelId = useAppStore(state => state.activeModelId);
  if (!trace && modelId) return <div className={styles.workbench}><Suspense fallback={<p role="status">正在装配模型结构…</p>}>
    <StructureExplorer selectedOpId={null} />
  </Suspense></div>;
  if (!trace?.ops.length) return <section className="panel"><h2>推理步骤</h2>
    <p>{loading ? '正在记录每一步的张量…' : '输入一段文字并运行推理，即可逐步查看词元向量。'}</p></section>;
  return <TraceStepper key={trace.trace_id} trace={trace}/>;
}
