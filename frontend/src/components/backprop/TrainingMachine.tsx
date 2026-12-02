import { lazy, Suspense, useMemo, useState } from 'react';
import { ArrowRight, Box, ChevronLeft, ChevronRight, Play } from 'lucide-react';
import { useAppStore } from '../../store/useAppStore';
import type { BackwardTraceSummary } from '../../types/extended';
import { buildConfiguredStructure } from '../macro/modelStructure';
import type { StructurePart } from '../macro/structureTypes';
import { AdamWInspector } from './AdamWInspector';
import { LossOverview, TapeOperation } from './TrainingReadouts';
import { buildTrainingMachine, phaseStage, readingFor, trainPhases, weightsForPart, type TrainPhase } from './trainingStructure';
import { PrincipleCard } from '../common/PrincipleCard';
import { trainingPartGuide } from '../../content/principleGuides';
import styles from './TrainingMachine.module.css';

const StructureCanvas = lazy(() => import('../macro/StructureCanvas'));

interface Props {
  result?: BackwardTraceSummary;
  formId:string;
  busy:boolean;
  canRun:boolean;
  writeBack:boolean;
}

const stageOf = (id: string) => id.split('/')[0];
export function TrainingMachine({result,formId,busy,canRun,writeBack}: Props) {
  const config = useAppStore(s => s.models.find(m => m.model_id === (result?.model_id ?? s.activeModelId))?.config);
  const base = useMemo(() => config && buildConfiguredStructure(config),[config]);
  const [phase,setPhase] = useState<TrainPhase>('forward');
  const [selection,setSelection] = useState<string | null>(null);
  const [expanded,setExpanded] = useState<string | null>(null);
  const [showData,setShowData] = useState(false);
  const [chosenParam,setChosenParam] = useState<string>();
  const [word,setWord] = useState(0);
  const parameter = result?.adamw_params.find(p => p.param_name === chosenParam)?.param_name ??
    result?.adamw_params.find(p => p.param_name === 'model.embed_tokens.weight')?.param_name ?? result?.adamw_params[0]?.param_name;
  const model = useMemo(() => base && buildTrainingMachine(base,phase,result,parameter),[base,phase,result,parameter]);
  const stage = model?.stages.find(s => s.id === stageOf(selection ?? ''));
  const unit = stage?.parts.find(p => p.id === selection);
  const selected = unit ?? stage;
  const layer = model?.stages.find(s => s.id === expanded);
  const reading = readingFor(selected,phase,result);
  const token = Math.min(word,Math.max(0,(result?.tokens.length ?? 1) - 1));
  const phaseIndex = trainPhases.findIndex(p => p.id === phase);
  const dataLabel = reading?.kind === 'module' ? '查看本次模块数值'
    : reading?.kind === 'parameter' ? '查看本次参数更新' : '查看本次损失';

  function changePhase(next: TrainPhase) {
    setShowData(false);
    setPhase(next);
    const stage = phaseStage[next];
    setSelection(next === 'forward' ? null : next === 'update' ? stage+'/apply' : stage);
    setExpanded(next === 'loss' || next === 'update' ? stage : null);
  }
  function pick(id: string) {
    const owner = model?.stages.find(s => s.id === stageOf(id));
    if (!owner) return;
    setShowData(false);
    if (owner.kind === 'optimizer') setPhase('update');
    else if (owner.kind === 'loss' && phase !== 'backward') setPhase('loss');
    else if (owner.kind !== 'loss' && phase === 'loss') setPhase('forward');
    setExpanded(owner.parts.length ? owner.id : null);
    setSelection(id);
    if (phase === 'update' && result) {
      const part = owner.parts.find(p=>p.id === id) ?? owner;
      const choices = weightsForPart(part,result);
      if (choices.length && !choices.includes(parameter ?? '')) setChosenParam(choices[0]);
    }
  }
  function seeUpdate(name: string) {
    changePhase('update'); setChosenParam(name); setShowData(true);
  }
  function overview() { setSelection(null); setExpanded(null); setShowData(false); }
  const epoch = result?.backward_id ?? '';
  const optimizer = phase === 'update';
  function describe(part: StructurePart) {
    if (part.kind === 'expert') return '这个位置属于前馈模块的专家网络。本次训练按整个前馈模块记录激活与梯度。';
    if (part.kind === 'head' || part.kind === 'query' || part.kind === 'key' || part.kind === 'value')
      return part.description + (result ? ' 本次训练在整个自注意力模块的输入、输出端采集数值。' : '');
    if (phase === 'backward' && part.id === phaseStage.loss) return '从交叉熵出发，把损失对预测分数的梯度送回词表投影。';
    return part.description;
  }
  if (!model) return <p className="panel" role="status">选择一个已加载的 MiniMind 模型，即可查看它的一步训练结构。</p>;
  return <section className={styles.machine} aria-label="训练三维工作台" data-backward-id={result?.backward_id ?? ''}
    data-phase={phase} data-lesson-path={selection || undefined}>
    <div className={styles.head}><h2><Box size={18}/>一步训练的三维结构</h2>
      <div className={styles.phases} role="group" aria-label="选择训练阶段">
        {trainPhases.map((p,i) => <button key={p.id} type="button" onClick={()=>changePhase(p.id)}
          aria-pressed={phase===p.id} aria-label={p.title}><b>{i+1}</b>{p.title}</button>)}
      </div>
    </div>
    <p className={styles.guide}>{trainPhases[phaseIndex].description}</p>
    <div className={styles.layout}>
      <Suspense fallback={<p role="status">正在打开训练整机…</p>}>
        <StructureCanvas structure={model} expandedStageId={layer?.id ?? null} selectedId={selected?.id ?? null} onPick={pick}/>
      </Suspense>
      <aside className={styles.notes} aria-label="训练部件说明">
        <div className={styles.selectors}><label>模型阶段 <select aria-label="训练模型阶段" value={stage?.id ?? ''} onChange={e=>e.target.value ? pick(e.target.value) : overview()}>
          <option value="">整机总览</option>{model.stages.map(s=><option key={s.id} value={s.id}>{s.label}</option>)}</select></label>
          {!!layer?.parts.length && <label>内部部件 <select aria-label="训练层内部件" value={unit?.id ?? ''} onChange={e=>pick(e.target.value || layer.id)}>
            <option value="">完整结构</option>{layer.parts.map(p=><option key={p.id} value={p.id}>{p.label}</option>)}</select></label>}
        </div>
        <h3>{selected?.label ?? '沿着一次训练读模型'}</h3>
        <p>{selected ? describe(selected) : '点开一层观察内部模块，也可以依次切换上方四个阶段，跟踪预测怎样变成权重更新。'}</p>
        <PrincipleCard guide={trainingPartGuide(selected, phase)} />
        {reading?.kind==='module' && <p className={styles.binding}>本次记录 · {reading.op.layer_idx !== null && `第 ${reading.op.layer_idx+1} 层 · `}{reading.op.name}</p>}
        {optimizer && parameter && <label className={styles.param}>当前参数<select aria-label="三维更新参数" value={parameter}
          onChange={e=>{setChosenParam(e.target.value);setSelection(phaseStage.update+'/apply');setExpanded(phaseStage.update);}}>
          {result?.adamw_params.map(p=><option key={p.param_name}>{p.param_name}</option>)}</select></label>}
        {!selection && model.stages.some(s=>s.kind==='layer') &&
          <button onClick={()=>pick(model.stages.find(s=>s.kind==='layer')!.id)}>拆开第一层 <ArrowRight size={13}/></button>}
        {reading && <button className="primary" aria-expanded={showData} onClick={()=>setShowData(!showData)}>{showData ? '收起数值' : dataLabel}</button>}
        {!result && (selected || phase!=='forward') && <button form={formId} type="submit" disabled={!canRun || busy} className="primary">
          <Play size={13}/>{busy ? '正在训练…' : writeBack ? '运行训练并写回模型' : '运行一步训练，查看实测数值'}</button>}
        {selection && <button onClick={overview}>合起训练整机</button>}
      </aside>
    </div>
    <footer className={styles.footer}><span>{stage ? [stage.label,unit?.label].filter(Boolean).join(' › ') : '训练整机'}</span>
      <button disabled={phaseIndex===0} onClick={()=>changePhase(trainPhases[phaseIndex-1].id)}><ChevronLeft size={13}/>上一阶段</button>
      <button disabled={phaseIndex===trainPhases.length-1} onClick={()=>changePhase(trainPhases[phaseIndex+1].id)}>下一阶段<ChevronRight size={13}/></button></footer>
    {result && showData && reading && <div className={styles.values} data-reading={reading.kind} key={epoch+'/'+phase+'/'+selected?.id}>
      {reading.kind === 'module' && <TapeOperation op={reading.op} result={result} showUpdate={seeUpdate} tokenIndex={token}
        setTokenIndex={setWord} direction={phase === 'backward' ? 'backward' : 'forward'} startSide={reading.side}/>}
      {reading.kind === 'metric' && <LossOverview result={result} field={reading.field}/>}
      {reading.kind === 'parameter' && <AdamWInspector result={result} field={reading.field} name={parameter} onSelect={setChosenParam}/>}
    </div>}
  </section>;
}
