import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowRight, ArrowLeft, BookOpen, Boxes, ChevronRight, CircleDot, Layers3, ListOrdered, Pause, Play, ScanLine, SkipBack, SkipForward, SlidersHorizontal } from 'lucide-react';
import { useAppStore } from '../../store/useAppStore';
import type { OpRecord, TensorRef, TraceSummary } from '../../types/api';
import { buildConfiguredStructure, buildModelStructure } from './modelStructure';
import type { ModelStructure, StructurePart, StructureStage } from './structureTypes';
import type { MathSource, Selection } from '../spatial/spatialTypes';
import { PrincipleCard } from '../common/PrincipleCard';
import { LayerCalculation } from '../common/LayerCalculation';
import { OperationFormula } from '../common/OperationFormula';
import { axisLabel } from '../micro/vectorSlice';
import { inferencePartGuide } from '../../content/principleGuides';
import styles from './StructureExplorer.module.css';

function stageInfo(stage: StructureStage) {
  switch (stage.kind) {
    case 'embedding': return {icon:Boxes, caption:'把每个词元变成向量'};
    case 'layer': return {icon:Layers3, caption:stage.parts.some(p=>p.kind==='router') ? '注意力与专家路由' : '注意力与前馈网络'};
    case 'finalNorm': return {icon:SlidersHorizontal, caption:'调整向量的尺度'};
    case 'vocabulary': return {icon:ListOrdered, caption:'给词表中的候选打分'};
    case 'sampling': return {icon:CircleDot, caption:'选出下一个词元'};
    default: return {icon:ScanLine, caption:stage.description};
  }
}

const StructureCanvas = lazy(() => import('./StructureCanvas').then(module => ({default: module.StructureCanvas})));
type OpenOperation = (id: string, coord?: number[]) => void;
interface Props {
  trace?: TraceSummary | null;
  selectedOpId: string | null;
  entryOpId?: string;
  headIndex?: number;
  tokenIndex?: number;
  onSelect?: (opId: string, tensorId?: string, coord?: number[]) => void;
  onInspect?: OpenOperation;
  onNumeric?: OpenOperation;
}

/** Resolve a schematic head / token to a coordinate of this recorded tensor. */
export function structureCoordinate(part: StructurePart, tensor: TensorRef, op: OpRecord | undefined, token: number) {
  return tensor.axis_names.map((axis, i) => {
    let index = 0;
    if (axis === 'head') index = part.headIndex ?? 0;
    if (axis === 'kv_head') index = part.kvHeadIndex ?? 0;
    if (['token','query_token','key_token'].includes(axis)) index = token;
    if (axis === 'routed_token' && Array.isArray(op?.attributes.routed_tokens)) index = op.attributes.routed_tokens.indexOf(token);
    return Math.min(tensor.shape[i] - 1, Math.max(0, index));
  });
}

export function StructureExplorer(props: Props) {
  const {trace} = props;
  const model = useAppStore(s => s.models.find(m => m.model_id === (trace?.model_id ?? s.activeModelId)));
  const structure = useMemo(() => trace ? buildModelStructure(trace, model?.config) : buildConfiguredStructure(model?.config ?? {}),
    [trace,model]);
  if (!structure?.stages.length) return <p className="panel" role="status">加载模型后即可查看整体结构。</p>;
  return <StructureBrowser key={trace?.trace_id ?? model?.model_id} {...props} structure={structure} />;
}

function StructureBrowser({trace, structure, selectedOpId, entryOpId, headIndex, tokenIndex: initialToken, onSelect, onInspect, onNumeric}: Props & {structure: ModelStructure}) {
  const [chosenToken,setTokenIndex] = useState(initialToken);
  const tokenIndex=chosenToken??0;
  const [dimension,setDimension]=useState(0);
  const inspectTensor = useAppStore(s => s.inspectTensor);
  const jump = useAppStore(s => s.jumpToWorkbench);
  const index = useMemo(() => {
    const map = new Map<string,{stage: StructureStage; node: StructurePart}>();
    for (const stage of structure.stages) {
      map.set(stage.id, {stage, node: stage});
      for (const node of stage.parts) map.set(node.id, {stage, node});
    }
    return map;
  }, [structure]);
  const ops = useMemo(() => new Map(trace?.ops.map(op => [op.op_id, op])), [trace]);
  const entry = entryOpId ? structure.opLocation.get(entryOpId) : undefined;
  const entryStage = entry && index.get(entry.stageId)?.stage;
  const entryHead = entryStage?.parts.find(p => p.kind === 'head' && p.headIndex === headIndex && p.opIds.includes(entryOpId!));
  const [selected, setSelected] = useState<string | null>(entryHead?.id ?? entry?.partId ?? entry?.stageId ?? null);
  const [expanded, setExpanded] = useState<string | null>(entryStage?.kind === 'layer' ? entryStage.id : null);
  const [memberId, setMemberId] = useState(entryOpId);
  const [tour, setTour] = useState(false);
  const [mathOpen, setMathOpen]=useState(false);
  const [locatedMath, setLocatedMath]=useState<{id:string;node:string;p:Selection}>();
  function showMath(open:boolean){setTour(false);setMathOpen(open);}
  const observed = useRef(selectedOpId);
  const located = selected ? index.get(selected) : undefined;
  const stage = located?.stage, node = located?.node;
  const layer = expanded ? index.get(expanded)?.stage : undefined;
  const op = node && ops.get(memberId && node.opIds.includes(memberId) ? memberId : node.opId ?? '');
  const tensor = op?.outputs[0] ? trace?.tensors[op.outputs[0].tensor_id] : node?.tensorId ? trace?.tensors[node.tensorId] : undefined;
  const coord = node && tensor ? structureCoordinate(node, tensor, op, tokenIndex) : undefined;
  const reader = useRef<HTMLElement>(null);
  useEffect(() => { if (reader.current) reader.current.scrollTop = 0; }, [selected]);
  const experts = layer?.parts.filter(part => part.kind === 'expert') ?? [];
  const edges = layer && node !== stage ? layer.edges : structure.edges;
  const math=useMemo<MathSource|undefined>(()=>trace && (op || !node || node.id.endsWith('/input')) ? {
    trace,part:node,op,head:headIndex,token:chosenToken,dimension:node?.kind==='layer'?dimension:undefined,inspect:onInspect,
    selected:locatedMath&&locatedMath.id===op?.op_id&&locatedMath.node===node?.id?locatedMath.p:undefined,
    locate:(id,position,p)=>{
      const where=structure.opLocation.get(id);
      const target=where && index.get(where.stageId);
      const operation=ops.get(id);
      if(!where||!target||!operation)return;
      const head=target.stage.parts.find(item=>item.kind==='head' && item.headIndex===p.head && item.opIds.includes(id));
      const anchor=head?.id??where.partId??where.stageId;
      setLocatedMath({id,node:anchor,p});
      setSelected(anchor);
      setExpanded(target.stage.kind==='layer'?target.stage.id:null);
      setMemberId(id);
      setTokenIndex(p.token);
      if(operation.op_type.startsWith('residual.'))setDimension(p.dim);
      observed.current=id;
      onSelect?.(id,operation.outputs[0]?.tensor_id,position);
      setMathOpen(false);
    },
  }:undefined,[trace,node,op,headIndex,chosenToken,dimension,onInspect,onSelect,index,ops,structure,locatedMath]);

  function focusOperation(id: string) {
    const where = structure.opLocation.get(id);
    if (!where) return;
    const group = index.get(where.stageId)?.stage;
    setExpanded(group?.kind === 'layer' ? group.id : null);
    setSelected(previous => {
      const part = previous && index.get(previous)?.node;
      return part && part.kind === 'head' && part.opIds.includes(id) ? part.id : where.partId ?? where.stageId;
    });
    setMemberId(id);
  }
  useEffect(() => {
    if (observed.current === selectedOpId) return;
    observed.current = selectedOpId;
    if (selectedOpId) {setTour(false); focusOperation(selectedOpId);}
  }, [selectedOpId, structure]);
  useEffect(()=>{
    if (node?.kind!=='head'||headIndex==null||headIndex===node.headIndex||!selectedOpId||!node.opIds.includes(selectedOpId))return;
    const next=layer?.parts.find(part=>part.kind==='head'&&part.headIndex===headIndex);
    if(next){setSelected(next.id);setLocatedMath(undefined);}
  },[headIndex,node,layer,selectedOpId]);
  function publishOperation(id: string, part: StructurePart) {
    const member = ops.get(id);
    const out = member?.outputs[0];
    const ref = out && trace?.tensors[out.tensor_id];
    observed.current = id;
    onSelect?.(id, out?.tensor_id, ref ? structureCoordinate(part, ref, member, tokenIndex) : undefined);
  }
  function select(id: string) {
    const target = index.get(id);
    if (!target) return;
    setLocatedMath(undefined);
    setTour(false);
    setExpanded(target.stage.kind === 'layer' ? target.stage.id : null);
    setSelected(id);
    const opId = target.node.kind === 'layer' ? target.node.opIds[0] : target.node.opId;
    setMemberId(opId);
    if (opId) publishOperation(opId, target.node);
  }
  function overview() {
    setTour(false); setSelected(null); setExpanded(null); setMemberId(undefined);
  }
  const stepIndex = memberId && trace ? trace.ops.findIndex(item => item.op_id === memberId) : -1;
  function follow(id: string) {
    const where = structure.opLocation.get(id);
    if (!where) return;
    const destination = node?.kind === 'head' && node.opIds.includes(id) ? node : index.get(where.partId ?? where.stageId)?.node;
    focusOperation(id);
    if (destination) publishOperation(id, destination);
  }
  useEffect(() => {
    if (!tour || !trace) return;
    const next = trace.ops[stepIndex + 1];
    if (!next) {setTour(false); return;}
    const timer = window.setTimeout(() => follow(next.op_id), 1100);
    return () => window.clearTimeout(timer);
  }, [tour, stepIndex, trace, onSelect]);

  function adjacent(direction: 'from' | 'to') {
    const other = direction === 'from' ? 'to' : 'from';
    const related = edges.filter(edge => edge[other] === selected).flatMap(edge => {
      const end = index.get(edge[direction])?.node;
      return end ? [{end, kind:edge.kind}] : [];
    });
    if (!related.length) return null;
    return <div className={styles.neighbours}><small>{direction === 'from' ? '来自' : '通往'}</small>
      {related.map(({end,kind}) => <button key={end.id + kind} title={kind === 'residual' ? '残差旁路' : kind === 'route' ? '路由分配' : '数据连接'}
        data-idle={trace && end.kind==='expert' && !end.opIds.length || undefined}
        onClick={() => select(end.id)}>{end.label}{trace && end.kind==='expert' && !end.opIds.length && ' · 未调用'}</button>)}</div>;
  }

  return <section className={styles.explorer} aria-label="整机结构浏览器" data-expanded-stage={expanded ?? ''} data-compact-lesson={!!selected||undefined}
    data-lesson-path={selected ? true : undefined}>
    <div className={styles.layout}>
      <div className={styles.viewport}>
        <Suspense fallback={<p role="status">正在装配模型结构…</p>}>
          <StructureCanvas structure={structure} expandedStageId={expanded} selectedId={selected} onPick={select}
            math={math} mathOpen={mathOpen} onMath={showMath}
            navigation={<div className={styles.settings}>
              {selected && <button onClick={overview} title="合起模型" aria-label="合起模型"><ArrowLeft size={16}/></button>}
              <select aria-label="选择模型阶段" value={stage?.id ?? ''} onChange={e => e.target.value ? select(e.target.value) : overview()}>
                <option value="">整机总览</option>{structure.stages.map(s => <option key={s.id} value={s.id}>{s.label}</option>)}
              </select>
              {layer && <><ChevronRight size={14}/><select aria-label="选择层内部件" value={node?.id === layer.id ? '' : node?.id ?? ''}
                onChange={e => select(e.target.value || layer.id)}><option value="">整层结构</option>
                {layer.parts.map(p => <option key={p.id} value={p.id}>{p.label}{trace && p.kind === 'expert' && !p.opIds.length ? '（本次未调用）' : ''}</option>)}
              </select></>}
            </div>}/>
        </Suspense>
      </div>
      <aside ref={reader} className={styles.reader} aria-label="结构说明">
        <div className={styles.title}>
          <BookOpen size={18}/>
          <h3>{node?.label ?? '模型路径'}</h3>
          {trace && (!node || node.opIds.length > 0) && <small>{node ? node.opIds.length : trace.ops.length} 步运算</small>}
        </div>
        {node ? <PrincipleCard guide={inferencePartGuide(node)} onAnimate={math?()=>showMath(true):undefined}
          example={trace && node.kind==='layer' && node.layer!==null && <LayerCalculation trace={trace} layer={node.layer}
            token={tokenIndex} onToken={setTokenIndex} initialDimension={dimension} onDimension={setDimension}
            onOpen={onInspect ? (step,position)=>onInspect(step.op_id,position) : undefined}/>}/>
          : <p>{trace ? '点「3D 公式」看注意力如何汇集信息。也可以先打开一层，选中部件，再看它的运算。' :
            '点开一层，先看结构和公式。运行推理后，才能代入这句话的数字。'}</p>}
        {!node && <div className={styles.stages}>
          {structure.stages.map(s => {
            const {icon: Icon, caption} = stageInfo(s);
            return <button key={s.id} onClick={() => select(s.id)} data-role={s.kind}>
              <span><Icon size={17}/></span><strong>{s.label}</strong><small>{caption}</small><ChevronRight size={15}/>
            </button>;
          })}
        </div>}
        {op && node && <section className={styles.details} aria-label="查看本次计算与数值">
          {node.opIds.length > 1 && <label>本模块的运算 <select aria-label="本模块的运算" value={op.op_id} onChange={e => {
            setTour(false); setMemberId(e.target.value); publishOperation(e.target.value, node);
          }}>{node.opIds.map(id => <option key={id} value={id}>{ops.get(id)?.display_name}</option>)}</select></label>}
          {node.opIds.length===1 && <strong>{op.display_name}</strong>}
          <p>{op.zh_explain}</p>
          {tensor && <p title={tensor.axis_names.join(' × ')}>输出 · {tensor.axis_names.map(axisLabel).join(' × ')} <code>{tensor.shape.join(' × ')}</code></p>}
          {trace && <details className={styles.rule}><summary>这一步的公式</summary>
            <OperationFormula trace={trace} op={op}/>
          </details>}
          {onInspect && <button className="primary" onClick={() => onInspect(op.op_id, coord)}>查看这一步的向量 <ArrowRight size={13}/></button>}
          {onNumeric && <button onClick={() => onNumeric(op.op_id, coord)}>逐格数值回放</button>}
        </section>}
        {node && !op && tensor && <button onClick={() => {inspectTensor(tensor.tensor_id, coord); jump('tensor');}}>查看本次输入张量</button>}
        {layer && <div className={styles.layerFacts}>
          <span>查询头 <b>{layer.parts.filter(p => p.kind === 'head').length}</b></span>
          {structure.kvHeads > 0 && <span>键值头 <b>{structure.kvHeads}</b></span>}
          {experts.length > 0 && <span>{trace ? '本句调用专家' : '配置专家数'} <b>{trace && experts.filter(p => p.opIds.length).length + ' / '}{experts.length}</b></span>}
        </div>}
        {layer && node === stage && <div className={styles.segments}>{[
          layer.parts.find(p => p.kind === 'head'), layer.parts.find(p => p.kind === 'router' || p.kind === 'gate'),
          layer.parts.find(p => p.kind === 'residual'),
        ].map(p => p && <button key={p.id} onClick={() => select(p.id)}>{p.label}<ChevronRight size={12}/></button>)}</div>}
        {node && <>{adjacent('from')}{adjacent('to')}</>}
        {layer && node?.kind === 'head' && node.kvHeadIndex !== undefined && <div className={styles.neighbours}>
          <small>共享第 {node.kvHeadIndex + 1} 组键和值</small>
          {layer.parts.filter(p => p.kind === 'head' && p.kvHeadIndex === node.kvHeadIndex).map(p =>
            <button key={p.id} onClick={() => select(p.id)} aria-pressed={p.id === node.id}>{p.label}</button>)}
        </div>}
        {trace && node?.kind === 'expert' && !node.opIds.length && <p className={styles.empty}>本次输入没有词元分到这个专家。</p>}
        {!node && <PrincipleCard guide={inferencePartGuide(null)} onAnimate={math?()=>showMath(true):undefined}/>}
      </aside>
    </div>
    {trace && trace.ops.length > 0 ? <div className={styles.tape} aria-label="在结构中跟随推理记录">
      <div className={styles.transport}>
        <button aria-label="上一步" title="上一步" disabled={stepIndex <= 0} onClick={() => {setTour(false);follow(trace.ops[stepIndex - 1].op_id);}}><SkipBack size={16}/></button>
        <button className="primary" onClick={() => {
          if (!tour && (stepIndex < 0 || stepIndex === trace.ops.length-1)) follow(trace.ops[0].op_id);
          setTour(!tour);
        }}>{tour ? <Pause size={15}/> : <Play size={15}/>}{tour ? '暂停跟随' : '沿结构播放'}</button>
        <button aria-label="下一步" title="下一步" disabled={stepIndex + 1 >= trace.ops.length} onClick={() => {setTour(false);follow(trace.ops[stepIndex + 1].op_id);}}><SkipForward size={16}/></button>
      </div>
      <input type="range" min={0} max={trace.ops.length} step={1} value={stepIndex+1}
        style={{backgroundImage:`linear-gradient(90deg, var(--accent) ${(stepIndex+1)*100/trace.ops.length}%, #d5e1f3 0)`}}
        aria-label="定位推理步骤" aria-valuetext={stepIndex < 0 ? '整机总览' : trace.ops[stepIndex].display_name}
        onChange={event=>{
          setTour(false);
          const number = event.currentTarget.valueAsNumber;
          if (!number) overview();
          else follow(trace.ops[number-1].op_id);
        }}/>
      <div className={styles.step}>
        <span title={stepIndex < 0 ? undefined : trace.ops[stepIndex].display_name}>{stepIndex < 0 ? '整机总览' : trace.ops[stepIndex].display_name}</span>
        {stepIndex < 0 ? <small>共 {trace.ops.length} 步</small> : <b>{stepIndex+1} <small>/ {trace.ops.length}</small></b>}
      </div>
    </div> : <p className={styles.pending}>当前显示模型配置。运行一次推理后，可沿真实运算播放并查看各模块的输出。</p>}
  </section>;
}

export default StructureExplorer;
