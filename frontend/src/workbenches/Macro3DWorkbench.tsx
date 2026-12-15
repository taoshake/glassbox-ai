import { AdvancedHeading } from '../components/common/AdvancedHeading';
import { SECTION_GUIDES } from '../content/principleGuides';
import structureCutawayArt from '../assets/illustrations/structure-cutaway.jpg';
import { lazy, Suspense, useCallback, useState } from 'react';
import { ArrowUpRight, Box, Columns2, GitFork, Layers3, SlidersHorizontal } from 'lucide-react';
import { OperationFormula } from '../components/common/OperationFormula';
import { tensorName, traceEntries } from '../components/inspector/tensorCatalog';
import { exactScalar, formatScalar } from '../components/common/ScalarFormat';
import type { ComputeNode } from '../components/macro/graphBuilder';
import { useAppStore } from '../store/useAppStore';
import type { OpRecord, TraceSummary } from '../types/api';
import styles from '../components/macro/Macro.module.css';

const ComputeGraph2D = lazy(() => import('../components/macro/ComputeGraph2D'));
const TensorCity3D = lazy(() => import('../components/macro/TensorCity3D'));
const StructureExplorer = lazy(() => import('../components/macro/StructureExplorer'));
const views = [
  { id: 'city', label: '模型结构 3D', icon: Box },
  { id: 'graph', label: '2D 流程图', icon: GitFork },
  { id: 'split', label: '结构与流程对照', icon: Columns2 },
] as const;
type View = typeof views[number]['id'];

export function cityWeightMembers(ops: OpRecord[], op: OpRecord) {
  const layer = ops.filter(member => member.layer_idx === op.layer_idx && member.params.length);
  const block = layer.filter(member => member.block === op.block);
  return block.length || op.layer_idx === null ? block : layer;
}

function Details({ trace, op, group, city, onSelect }: {
  trace: TraceSummary;
  op: OpRecord;
  group: ComputeNode | null;
  city: boolean;
  onSelect: (id: string, tensorId?: string) => void;
}) {
  const currentId = useAppStore(state => state.selectedTensorId);
  const jump = useAppStore(state => state.jumpToWorkbench);
  const selectParam = useAppStore(state => state.selectParam);
  const [preferredWeight, setPreferredWeight] = useState('');
  const members = group?.ops ?? [op];
  const weights = new Map((city ? cityWeightMembers(trace.ops, op) : members).flatMap(member =>
    member.params.map(param => [param.param_name, { member, param }] as const)));
  const selectedParam = op.params.find(p => p.tensor_id === currentId);
  const weightName = weights.has(preferredWeight) ? preferredWeight :
    selectedParam?.param_name ?? op.params[0]?.param_name ?? weights.keys().next().value;
  const weight = weightName && weights.get(weightName);
  const slots = [...op.outputs, ...op.params];
  const slot = slots.find(item => item.tensor_id === currentId) ?? op.outputs[0];
  const tensor = slot && trace.tensors[slot.tensor_id];
  const label = tensor && tensorName(tensor,new Map(traceEntries(trace).map(entry=>[entry.id,entry])));
  const output = trace.tensors[op.outputs[0]?.tensor_id];

  return <>
    {group && members.length > 1 && <div className={styles.groupInfo}>
      <strong>{group.title}</strong>
      <span>{members.length} 个算子 · 合计 {formatScalar(group.durationMs, 3)} ms</span>
      <label>组内算子
        <select value={op.op_id} onChange={event => onSelect(event.target.value)}>
          {members.map(member => <option key={member.op_id} value={member.op_id}>第 {member.op_index + 1} 步 · {member.display_name}</option>)}
        </select>
      </label>
    </div>}
    <div className={styles.opHeader}>
      <small title={op.op_id}>{op.layer_idx === null ? '模型级算子' : `第 ${op.layer_idx + 1} 层`} · 第 {op.op_index + 1} 步</small>
      <h3 title={op.op_type}>{op.display_name}</h3>
    </div>
    <p>{op.zh_explain}</p>
    <OperationFormula op={op} trace={trace}/>
    <dl className={styles.metrics}>
      <div><dt>输出形状</dt><dd>{output ? `[${output.shape.join(', ')}]` : '—'}</dd></div>
      <div><dt>输出 L2 范数</dt><dd title={output?.stats?.l2_norm != null ? exactScalar(output.stats.l2_norm) : undefined}>{formatScalar(output?.stats?.l2_norm ?? null, 5)}</dd></div>
      <div><dt>算子耗时</dt><dd>{formatScalar(op.duration_ms, 3)} ms</dd></div>
    </dl>
    <div className={styles.actions}>
      <button onClick={() => jump('stepper', op.op_id)}>在推理图中查看这一步<ArrowUpRight size={15}/></button>
      {slots.length > 1 && <label>检查张量
        <select value={slot?.tensor_id ?? ''} onChange={event => onSelect(op.op_id, event.target.value)}>
          {slots.map(item => <option key={item.slot + item.tensor_id} value={item.tensor_id}>
            {'param_name' in item ? '权重' : '输出'} · {item.slot}
          </option>)}
        </select>
      </label>}
      {tensor && <span className={styles.tensorName} title={tensor.tensor_id}>{label} [{tensor.shape.join(' × ')}]</span>}
      <button disabled={!tensor} onClick={() => {
        if (!tensor) return;
        if (currentId !== tensor.tensor_id) onSelect(op.op_id, tensor.tensor_id);
        jump('tensor');
      }}>在张量显微镜看全数值<ArrowUpRight size={15}/></button>
      {weights.size > 1 && <label>{city ? '所在层或模块的关联权重' : '关联权重'}
        <select value={weightName ?? ''} onChange={event => setPreferredWeight(event.target.value)}>
          {Array.from(weights.keys(), name => <option key={name}>{name}</option>)}
        </select>
      </label>}
      <button disabled={!weight} title={weight ? weight.param.param_name : '当前节点没有关联权重'} onClick={() => {
        if (weight) {
          onSelect(weight.member.op_id, weight.param.tensor_id);
          selectParam(weight.param.param_name);
        }
      }}>查看关联权重<ArrowUpRight size={15}/></button>
    </div>
  </>;
}

export default function Macro3DWorkbench() {
  const trace = useAppStore(state => state.activeTrace);
  const selectedOpId = useAppStore(state => state.selectedOpId);
  const selectedTensorId = useAppStore(state => state.selectedTensorId);
  const selectedCoord = useAppStore(state => state.selectedCoord);
  const tensor = selectedTensorId && trace?.tensors[selectedTensorId];
  const headAxis = tensor ? tensor.axis_names.indexOf('head') : -1;
  const tokenAxis = tensor ? tensor.axis_names.findIndex(axis => axis === 'token' || axis === 'query_token') : -1;
  const selectOp = useAppStore(state => state.selectOp);
  const loading = useAppStore(state => state.loadingTrace);
  const [view, setView] = useState<View>('city');
  const [showNumbers, setShowNumbers] = useState(false);
  const [graphNode, setGraphNode] = useState<ComputeNode | null>(null);
  const op = trace?.ops.find(item => item.op_id === selectedOpId);
  const group = view !== 'city' && op && graphNode?.ops.includes(op) ? graphNode : null;
  const select = useCallback((id: string, tensorId?: string, coord?: number[]) => {
    if (!tensorId) return selectOp(id);
    const member = useAppStore.getState().activeTrace?.ops.find(item => item.op_id === id);
    const param = member?.params.find(item => item.tensor_id === tensorId);
    if (!param && !member?.outputs.some(item => item.tensor_id === tensorId)) return selectOp(id);
    // Keep the clicked weight or secondary output associated with its operator in both panes.
    useAppStore.setState({ selectedOpId: id, selectedTensorId: tensorId, selectedParamName: param?.param_name ?? null, selectedCoord: coord ?? null });
  }, [selectOp]);
  return <main className={styles.workbench}>
    <AdvancedHeading
      title="模型结构与计算图"
      subtitle="在三维模型中点开任意一层，再切到流程图，找出每一步用了哪些输入。"
      guide={SECTION_GUIDES.tool_macro}
      illustration={structureCutawayArt}
      icon={Layers3}
    >
      {trace && <span>{new Set(trace.ops.flatMap(item => item.layer_idx === null ? [] : [item.layer_idx])).size} 层 · {trace.total_ops} 个算子</span>}
    </AdvancedHeading>
    <div className={styles.views} role="group" aria-label="计算图视图">
      {views.map(({ id, label, icon: Icon }) => <button key={id} aria-pressed={view === id} onClick={() => setView(id)}>
        <Icon size={16} aria-hidden/>{label}
      </button>)}
    </div>
    <div className={view === 'graph' ? styles.layout : styles.single}>
      {trace?.ops.length ? <div key={trace.trace_id} className={view === 'split' ? styles.split : styles.single}>
        {view !== 'city' && <Suspense fallback={<p className={styles.empty} role="status">正在加载分层计算图…</p>}>
          <ComputeGraph2D trace={trace} selectedOpId={selectedOpId} onSelect={select} onNodeChange={setGraphNode}/>
        </Suspense>}
        {view !== 'graph' && <Suspense fallback={<p className={styles.empty} role="status">正在加载模型结构…</p>}>
          <StructureExplorer trace={trace} selectedOpId={selectedOpId} onSelect={select}
            entryOpId={view==='split' || op?.layer_idx!=null ? op?.op_id : undefined}
            headIndex={selectedCoord?.[headAxis]} tokenIndex={selectedCoord?.[tokenAxis]} onInspect={(id,coord) => {
            const state = useAppStore.getState();
            state.jumpToWorkbench('stepper', id);
            const out = trace.ops.find(item => item.op_id === id)?.outputs[0];
            if (out && coord) state.inspectTensor(out.tensor_id, coord);
          }}/>
        </Suspense>}
      </div> : view !== 'graph' ? <Suspense fallback={<p role="status">正在装配模型结构…</p>}>
        <StructureExplorer selectedOpId={null}/>
      </Suspense> : <div className={styles.empty} role="status">
        <GitFork size={26} aria-hidden/>
        <p>{loading ? '正在等待前向追踪结果…' : trace ? '本次追踪没有记录算子。' : '在上方运行前向追踪，即可查看本次计算的算子与张量。'}</p>
      </div>}
      {view === 'graph' && <aside className={styles.details} aria-label="节点详情">
        <h2><SlidersHorizontal size={16} aria-hidden/>节点详情</h2>
        {trace && op ? <Details key={trace.trace_id + op.op_id} trace={trace} op={op} group={group} city={false} onSelect={select}/> :
          <p>选择计算图节点或三维模块，可查看算子、输出张量与关联权重。</p>}
      </aside>}
    </div>
    {trace && <details className={styles.numericTool} onToggle={e => setShowNumbers(e.currentTarget.open)}>
      <summary>进阶数值工具 · 张量取值与矩阵乘法扫掠</summary>
      {showNumbers && <Suspense fallback={<p role="status">正在加载数值工具…</p>}>
        <div className={styles.layout}>
          <TensorCity3D trace={trace} selectedOpId={selectedOpId} selectedTensorId={selectedTensorId}
            selectedCoord={selectedCoord} onSelect={select}/>
          {op && <aside className={styles.details}><h2>所选数值模块</h2>
            <Details key={trace.trace_id + op.op_id} trace={trace} op={op} group={null} city onSelect={select}/></aside>}
        </div>
      </Suspense>}
    </details>}
  </main>;
}
