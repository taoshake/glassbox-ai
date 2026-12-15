import { lazy, Suspense, useMemo, useState } from 'react';
import { ArrowLeft, ArrowRight, CheckCircle2, LocateFixed, MousePointerClick, RotateCcw } from 'lucide-react';
import type { Comparison } from '../common/seasonExperiment';
import { buildModelStructure } from '../macro/modelStructure';
import type { MathSource } from '../spatial/spatialTypes';
import { percent } from './lessonData';
import styles from './PracticeMap.module.css';

const StructureCanvas = lazy(() => import('../macro/StructureCanvas'));

interface Props {
  active: boolean;
  result: Comparison;
  onInspect: (opId: string, coord: number[]) => void;
}

export default function PracticeMap({result, onInspect, active}: Props) {
  const {after, target} = result;
  const model = useMemo(() => buildModelStructure(after.trace), [after.trace]);
  const [step, setStep] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const [mathOpen,setMathOpen]=useState(false);
  const math=useMemo<MathSource|undefined>(()=>{
    const stage=model.stages.find(s=>s.id===selected||s.parts.some(p=>p.id===selected));
    const part=stage?.parts.find(p=>p.id===selected)??stage;
    if(!part||!part.opIds.length)return;
    const op=after.trace.ops.find(o=>o.op_id===(part.kind==='layer'?part.opIds[0]:part.opId));
    return {trace:after.trace,part,op,candidateId:target.id,token:after.trace.tokens.length-1};
  },[after.trace,model,selected,target.id]);
  const [feedback, setFeedback] = useState<{message: string; success: boolean}>();
  const layer = model.stages.find(stage => stage.kind === 'layer' && stage.layer === 0);
  const expanded = model.stages.find(stage => stage.kind === 'layer' &&
    (stage.id === selected || stage.parts.some(part => part.id === selected)));
  const probability = after.trace.ops.find(op => op.op_type === 'sampling.raw_probs');
  const tasks = [
    {
      target: model.stages.find(stage => stage.kind === 'embedding'),
      question: '谁把文字变成数字？',
      hint: '点最左边叠起来的薄片，或点它上方的「词嵌入」。',
      answer: `词嵌入为每个词元查出 ${after.width} 个数，组成向量。`,
    },
    {
      target: layer?.parts.find(part => part.kind === 'head'),
      question: '谁负责回头找线索？',
      hint: expanded === layer
        ? '点盒子里任意一个蓝色圆形镜头，它就是注意力头。'
        : '点「第 1 层」打开透明盒，找出里面的注意力头。',
      answer: '注意力头为能看到的位置分配权重，再把信息汇集起来。',
    },
    {
      target: model.stages.find(stage => stage.kind === 'vocabulary'),
      question: '谁给候选词元打分？',
      hint: '点「采样」左边竖起的书页，或从「按名称选择」里找「词表投影」。',
      answer: '词表投影给每个候选打分，下一步再把分数换成概率。',
    },
  ];
  const task = tasks[step];

  function overview() {
    setSelected(null);
    if (!feedback?.success) setFeedback(undefined);
  }

  function pick(id: string) {
    const stage = model.stages.find(item => item.id === id || item.parts.some(p => p.id === id));
    if (!stage) return;
    const node = stage.parts.find(part => part.id === id) ?? stage;
    setSelected(id);
    if (!task) return;
    if (step === 1 && node.id === layer?.id) {
      setFeedback({success: true, message: '第 1 层打开了。这里有几个注意力头，能同时寻找不同的线索。'});
      return;
    }
    const correct = node.id === task.target?.id || (step === 1 && stage === layer && node.kind === 'head');
    if (correct) {
      setStep(step + 1);
      setFeedback({success: true, message: task.answer});
    } else {
      setFeedback({success: false, message: `你点到了「${node.label}」。${node.description}`});
    }
  }

  function restart() {
    setStep(0);
    setFeedback(undefined);
    setSelected(null);
  }

  const navigation = <div className={styles.navigation}>
    {selected && <button type="button" onClick={overview}><ArrowLeft size={14}/>总览</button>}
    <select aria-label="按名称选择部件" value="" onChange={event => pick(event.target.value)}>
      <option value="" disabled>按名称选择</option>
      {expanded && <optgroup label={expanded.label + '内部'}>
        {expanded.parts.map(part => <option key={part.id} value={part.id}>{part.label}</option>)}
      </optgroup>}
      <optgroup label="整机">
        {model.stages.map(stage => <option key={stage.id} value={stage.id}>{stage.label}</option>)}
      </optgroup>
    </select>
  </div>;

  return <section className={styles.practice} aria-label="在真实模型中找部件">
    <div className={styles.canvas}>
      <Suspense fallback={<p role="status">正在展开训练后的模型…</p>}>
        {active && <StructureCanvas structure={model} selectedId={selected} expandedStageId={expanded?.id ?? null}
          onPick={pick} navigation={navigation} math={math} mathOpen={mathOpen} onMath={setMathOpen}/>}
      </Suspense>
    </div>
    <div className={styles.coach}>
      <div className={styles.progress} aria-label={`已找到 ${step} / ${tasks.length} 个部件`}>
        {tasks.map((item,index) => <i key={item.question} data-filled={index < step} />)}
        <span>{step} / {tasks.length}</span>
      </div>
      <div aria-live="polite" aria-atomic="true">
        <h3>{task?.question ?? '三个部件都找到了！'}</h3>
        {task && <p className={styles.hint}><MousePointerClick size={17}/>
          {expanded && (step !== 1 || expanded !== layer) ? '先点画布左上角的「总览」，回到整台模型。' : task.hint}
        </p>}
        {feedback && <p className={styles.feedback} data-success={feedback.success}>
          {feedback.success && <CheckCircle2 size={16}/>}{feedback.message}
        </p>}
      </div>
      {task ? <button type="button" className={styles.help} onClick={() => task.target && pick(task.target.id)}
        disabled={!task.target}><LocateFixed size={16}/>帮我定位</button> : <>
        <p>去工作台找编号 <b>{target.id}</b> 的「{target.display}」。那一格的概率约为 {Number(after.targetProbability.toPrecision(4))}，写成百分数就是
          <strong title={String(after.targetProbability)}> {percent(after.targetProbability)}</strong>。</p>
        {probability && <button type="button" className="primary" onClick={() => onInspect(probability.op_id,[target.id])}>
          去核对「{target.display}」的概率 <ArrowRight size={15}/>
        </button>}
        <button type="button" className={styles.restart} onClick={restart}><RotateCcw size={14}/>再找一遍</button>
      </>}
    </div>
  </section>;
}
