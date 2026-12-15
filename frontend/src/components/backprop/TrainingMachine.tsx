import { lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowDown, ArrowLeft, ArrowRight, BookOpen, ChevronLeft, ChevronRight, Goal, MoveLeft, Play, SlidersHorizontal, Waypoints } from 'lucide-react';
import { useAppStore } from '../../store/useAppStore';
import type { BackwardTraceSummary } from '../../types/extended';
import { buildConfiguredStructure } from '../macro/modelStructure';
import type { StructurePart } from '../macro/structureTypes';
import type { MathSource } from '../spatial/spatialTypes';
import { AdamWInspector } from './AdamWInspector';
import { LossOverview, TapeOperation } from './TrainingReadouts';
import { buildTrainingMachine, phaseStage, readingFor, trainPhases, weightsForPart, type TrainPhase } from './trainingStructure';
import { PrincipleCard } from '../common/PrincipleCard';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { trainingPartGuide } from '../../content/principleGuides';
import styles from './TrainingMachine.module.css';

const StructureCanvas = lazy(() => import('../macro/StructureCanvas'));

interface Props {
  active:boolean;
  result?: BackwardTraceSummary;
  formId:string;
  busy:boolean;
  canRun:boolean;
  writeBack:boolean;
}

const stageOf = (id: string) => id.split('/')[0];
const phaseIcons = {forward: Waypoints, loss: Goal, backward: MoveLeft, update: SlidersHorizontal};
const phaseHints = {forward: '猜下一个词元', loss: '与正确答案比较', backward: '找出调整方向', update: '用梯度修正权重'};

function PredictionPreview({result,token,onSelect}: {result:BackwardTraceSummary;token:number;onSelect:(position:number)=>void}) {
  const index = Math.min(token,result.per_token_loss.length-1);
  const prediction = result.per_token_loss[index];
  const peak = result.per_token_loss.reduce((maximum, row)=>Math.max(maximum,row.nll_loss),0);
  const chart = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const area = chart.current;
    const item = area?.children[index] as HTMLElement | undefined;
    if (!area || !item) return;
    if (item.offsetLeft < area.scrollLeft || item.offsetLeft + item.offsetWidth > area.scrollLeft + area.clientWidth) {
      area.scrollLeft = item.offsetLeft + (item.offsetWidth-area.clientWidth)/2;
    }
  }, [index,result]);
  if (!prediction) return null;
  return <div className={styles.prediction}>
    <label>各位置的损失<select aria-label="预测位置" value={index} onChange={e=>onSelect(Number(e.target.value))}>
      {result.per_token_loss.map((_,i)=><option key={i} value={i}>第 {i+1} 个 · {result.tokens[i].display}</option>)}
    </select></label>
    <div className={styles.lossBars} role="group" aria-label="按位置查看预测损失，柱越高损失越大" ref={chart}>
      {result.per_token_loss.map((row,i) =>
        <button key={i} type="button" aria-pressed={i===index} onClick={()=>onSelect(i)}
          title={`第 ${i+1} 个位置 · 正确答案「${row.target_token.display}」 · 损失 ${exactScalar(row.nll_loss)}`}
          aria-label={`第 ${i+1} 个位置「${result.tokens[i].display}」，损失 ${formatScalar(row.nll_loss,4)}`}>
          <i aria-hidden="true" style={{height:peak>0 ? 30*row.nll_loss/peak : 0}}/>
          <span>{result.tokens[i].display}</span>
        </button>
      )}
    </div>
    <div className={styles.answer}>
      <span>正确答案 <b>{prediction.target_token.display}</b></span>
      <span>目标概率 <b title={exactScalar(prediction.target_prob)}>
        {prediction.target_prob.toLocaleString('zh-CN',{style:'percent',maximumSignificantDigits:3})}
      </b></span>
      <span>损失 <b title={exactScalar(prediction.nll_loss)}>{formatScalar(prediction.nll_loss,3)}</b></span>
    </div>
  </div>;
}

export function TrainingMachine({active,result,formId,busy,canRun,writeBack}: Props) {
  const config = useAppStore(s => s.models.find(m => m.model_id === (result?.model_id ?? s.activeModelId))?.config);
  const base = useMemo(() => config && buildConfiguredStructure(config),[config]);
  const [phase,setPhase] = useState<TrainPhase>('forward');
  const [selection,setSelection] = useState<string | null>(null);
  const [expanded,setExpanded] = useState<string | null>(null);
  const [showData,setShowData] = useState(false);
  const [mathOpen,setMathOpen]=useState(false);
  function showMath(open:boolean){setShowData(false);setMathOpen(open);}
  const [chosenParam,setChosenParam] = useState<string>();
  const [word,setWord] = useState(0);
  const values = useRef<HTMLDivElement>(null);
  const notes = useRef<HTMLElement>(null);
  useEffect(() => { notes.current?.scrollTo({top:0}); }, [phase,selection]);
  useEffect(() => {
    if (!showData || !values.current || values.current.closest('[hidden]')) return;
    if (values.current.getBoundingClientRect().top > window.innerHeight * .65) {
      values.current.scrollIntoView({block:'start',behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});
    }
  },[showData,phase,selection]);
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
  const phaseStats = result && {
    forward: {label:'预测位置', value:result.per_token_loss.length + ' 处'},
    loss: {label:'总损失', value:formatScalar(result.total_loss,4)},
    backward: {label:'裁剪前梯度范数', value:formatScalar(result.grad_global_norm_before_clip,4)},
    update: {label:'参数张量', value:result.adamw_params.length + ' 组'},
  };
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
  function chooseParameter(name:string) {
    setChosenParam(name);
    if (stage?.kind!=='optimizer') {
      setSelection(phaseStage.update+'/apply');
      setExpanded(phaseStage.update);
    }
  }
  function overview() { setSelection(null); setExpanded(null); setShowData(false); }
  const epoch = result?.backward_id ?? '';
  const optimizer = phase === 'update';
  const math=useMemo<MathSource|undefined>(()=>result?{training:result,part:selected,phase,token,parameter}:undefined,
    [result,phase,selected,token,parameter]);
  const guidePart = phase==='backward' && selected?.id===phaseStage.loss ? undefined : selected;
  function describe(part: StructurePart) {
    if (part.kind === 'expert') return '这个位置属于前馈模块的专家网络。本次训练按整个前馈模块记录激活与梯度。';
    if (part.kind === 'head' || part.kind === 'query' || part.kind === 'key' || part.kind === 'value')
      return part.description + (result ? ' 本次训练在整个自注意力模块的输入、输出端采集数值。' : '');
    if (phase === 'backward' && part.id === phaseStage.loss) return '从交叉熵出发，把损失对预测分数的梯度送回词表投影。';
    return part.description;
  }
  if (!active) return null;
  if (!model) return <p className="panel" role="status">选择一个已加载的 MiniMind 模型，即可查看它的一步训练结构。</p>;
  return <section className={styles.machine} aria-label="训练三维工作台" data-backward-id={result?.backward_id ?? ''}
    data-phase={phase} data-lesson-path={selection || undefined}>
    <div className={styles.phases} role="group" aria-label="选择训练阶段">
      {trainPhases.map(p => {
        const Icon = phaseIcons[p.id];
        const stat = phaseStats?.[p.id];
        return <button key={p.id} type="button" onClick={()=>changePhase(p.id)} aria-pressed={phase===p.id} aria-label={p.title}>
          <Icon size={20} aria-hidden="true"/>
          <span><strong>{p.title}</strong>
            {stat ? <small title={stat.label}><span>{stat.label} </span>{stat.value}</small> : <small className={styles.hint}>{phaseHints[p.id]}</small>}
          </span>
          <ChevronRight size={15} aria-hidden="true"/>
        </button>;
      })}
    </div>
    <div className={styles.layout}>
      <Suspense fallback={<p role="status">正在打开训练整机…</p>}>
        <StructureCanvas structure={model} expandedStageId={layer?.id ?? null} selectedId={selected?.id ?? null} onPick={pick}
          math={math} mathOpen={mathOpen} onMath={showMath}
          navigation={<div className={styles.selectors}>
            {selection && <button type="button" aria-label="合起训练整机" title="合起训练整机" onClick={overview}><ArrowLeft size={16}/></button>}
            <select aria-label="训练模型阶段" value={stage?.id ?? ''} onChange={e=>e.target.value ? pick(e.target.value) : overview()}>
              <option value="">整机总览</option>{model.stages.map(s=><option key={s.id} value={s.id}>{s.label}</option>)}
            </select>
            {!!layer?.parts.length && <><ChevronRight size={14}/><select aria-label="训练层内部件" value={unit?.id ?? ''} onChange={e=>pick(e.target.value || layer.id)}>
              <option value="">完整结构</option>{layer.parts.map(p=><option key={p.id} value={p.id}>{p.label}</option>)}
            </select></>}
          </div>}/>
      </Suspense>
      <aside className={styles.notes} aria-label="训练部件说明" ref={notes}>
        <h3><BookOpen size={18}/>{selected?.label ?? trainPhases[phaseIndex].title}</h3>
        <p>{selected ? describe(selected) : trainPhases[phaseIndex].description}</p>
        {result && ((!selected && phase==='forward') || selected?.id===phaseStage.loss && phase==='loss') &&
          <PredictionPreview result={result} token={token} onSelect={setWord}/>}
        {reading?.kind==='module' && <p className={styles.binding}>本次记录 · {reading.op.layer_idx !== null && `第 ${reading.op.layer_idx+1} 层 · `}{reading.op.name}</p>}
        {optimizer && parameter && <label className={styles.param}>当前参数<select aria-label="三维更新参数" value={parameter}
          onChange={e=>chooseParameter(e.target.value)}>
          {result?.adamw_params.map(p=><option key={p.param_name}>{p.param_name}</option>)}</select></label>}
        <div className={styles.noteActions}>
        {!selection && model.stages.some(s=>s.kind==='layer') &&
          <button onClick={()=>pick(model.stages.find(s=>s.kind==='layer')!.id)}>拆开第一层 <ArrowRight size={13}/></button>}
        {selected?.kind==='layer' && phase!=='update' && selected.id===layer?.id &&
          layer.parts.filter(p=>p.kind==='query' || p.kind==='gate' || p.kind==='router').map(part=>
            <button key={part.id} onClick={()=>pick(part.id)}>{part.label}<ArrowRight size={13}/></button>)}
        {reading && <button className="primary" aria-expanded={showData} onClick={()=>setShowData(!showData)}>{showData ? '收起数值' : dataLabel}<ArrowDown size={14}/></button>}
        {!result && (selected || phase!=='forward') && <button form={formId} type="submit" disabled={!canRun || busy} className="primary">
          <Play size={13}/>{busy ? '正在训练…' : writeBack ? '运行训练并写回模型' : '运行一步训练，查看实测数值'}</button>}
        </div>
        {!result && <p className={styles.binding}>运行一步训练后，点画布上方的「3D 公式」，用这次的读数演示运算。</p>}
        <PrincipleCard guide={trainingPartGuide(guidePart, phase)} onAnimate={math?()=>showMath(true):undefined}/>
      </aside>
    </div>
    <footer className={styles.footer}><span>{stage ? [stage.label,unit?.label].filter(Boolean).join(' › ') : '训练整机'}</span>
      <button disabled={phaseIndex===0} onClick={()=>changePhase(trainPhases[phaseIndex-1].id)}><ChevronLeft size={13}/>上一阶段</button>
      <button disabled={phaseIndex===trainPhases.length-1} onClick={()=>changePhase(trainPhases[phaseIndex+1].id)}>下一阶段<ChevronRight size={13}/></button></footer>
    {result && showData && reading && <div className={styles.values} ref={values} data-reading={reading.kind} key={epoch+'/'+phase+'/'+selected?.id}>
      {reading.kind === 'module' && <TapeOperation op={reading.op} result={result} showUpdate={seeUpdate} tokenIndex={token}
        initialParameter={selected ? weightsForPart(selected,result)[0] : undefined}
        setTokenIndex={setWord} direction={phase === 'backward' ? 'backward' : 'forward'} startSide={reading.side}/>}
      {reading.kind === 'metric' && <LossOverview result={result} field={reading.field} tokenIndex={token} onSelect={setWord}/>}
      {reading.kind === 'parameter' && <AdamWInspector result={result} field={reading.field} name={parameter} onSelect={chooseParameter}/>}
    </div>}
  </section>;
}
