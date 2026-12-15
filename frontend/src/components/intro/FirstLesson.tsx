import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, ChevronRight, Flower2, GraduationCap, Leaf, RotateCcw, Snowflake } from 'lucide-react';
import seasons from '../../assets/illustrations/season-cube.png';
import { useAppStore } from '../../store/useAppStore';
import { prepareSeasonExperiment, seasonPrompt, useSeasonExperiment } from '../common/seasonExperiment';
import { percent } from './lessonData';
import { TokenLab } from './TokenLab';
import { PredictionLab, TrainingLab } from './PredictionLab';
import styles from './FirstLesson.module.css';

const PracticeMap = lazy(()=>import('./PracticeMap'));
const chapters = [
  {name:'猜下一个字',title:'下一个字，你和 AI 猜得一样吗？',next:'看看模型怎样读这句话'},
  {name:'文字变数字',title:'模型怎样把文字变成数字？',next:'看看它怎样读前文'},
  {name:'回头找线索',title:'两个逗号，模型怎么分得清？',next:'看看它会选哪个字'},
  {name:'给候选打分',title:'模型怎样选出下一个词元？',next:'试着教会模型'},
  {name:'亲手训练',title:'怎样让模型学会接龙？',next:'到 3D 模型里试一试'},
  {name:'自己找一遍',title:'你能在模型里找到这三个部件吗？'},
];

function Guess({guess,onGuess}:{guess:string;onGuess:(word:string)=>void}) {
  const {baseline}=useSeasonExperiment();
  return <>
    <p className={styles.lead}>玩一次四季接龙。先猜一个字，再打开模型，看看它怎么选，最后亲手教它学会这句话。</p>
    <div className={styles.phrase} aria-label={seasonPrompt+(guess||'空格')}>
      {seasonPrompt}<span data-filled={!!guess}>{guess||'?'}</span>
    </div>
    <p className={styles.question}>选一个字，填进空格</p>
    <div className={styles.choices} role="group" aria-label="选择你的答案">
      {([{word:'冬',Icon:Snowflake},{word:'秋',Icon:Leaf},{word:'春',Icon:Flower2}]).map(({word,Icon})=>
        <button key={word} onClick={()=>onGuess(word)} aria-pressed={word===guess}><Icon size={23} strokeWidth={1.7}/>{word}</button>)}
    </div>
    {baseline && guess && <div className={styles.reveal} role="status">
      <div>
        <span>你选了 <b>{guess}</b></span>
        <span>原文接 <b>{baseline.target.display}</b></span>
        <span>模型最看好 <b>{baseline.before.prediction==='，'?'逗号「，」':baseline.before.prediction}</b></span>
      </div>
      <p>{guess===baseline.target.display ? '你猜对了。' : '可以再选一次。'}
        小模型还没训练过，给「{baseline.target.display}」的概率只有 <strong>{percent(baseline.before.targetProbability)}</strong>。一起看看这个数从哪来。</p>
    </div>}
  </>;
}

export default function FirstLesson({active,leave}:{active:boolean; leave:()=>void}) {
  const {baseline,result,busy,message,error}=useSeasonExperiment();
  const [guess,setGuess]=useState('');
  const [step,setStep]=useState(0);
  const [reached,setReached]=useState(0);
  const [selected,setSelected]=useState(-1);
  const [opening,setOpening]=useState(false);
  const [openError,setOpenError]=useState('');
  const title = useRef<HTMLHeadingElement>(null);
  const ready = !!guess && !!baseline;
  const chapter = chapters[step];
  const canAdvance = ready && (step !== 4 || !!result);

  useEffect(()=>{
    if (!active) return;
    title.current?.focus({preventScroll:true});
    window.scrollTo(0,0);
  },[step,active]);

  function navigate(to:number) {
    setStep(to);
    setReached(previous=>Math.max(previous,to));
    setOpenError('');
  }
  function choose(word:string) {
    setGuess(word);
    void prepareSeasonExperiment();
  }
  async function explore(opId?:string,coord?:number[]) {
    if (opening || !result) return;
    setOpening(true);
    setOpenError('');
    try {
      const opened = await useAppStore.getState().openLessonTrace(result.after.trace,opId,coord,result.target.display);
      if (opened) leave();
    } catch {
      setOpenError('暂时打不开课堂里的记录。请检查本地服务，或点右上角「直接探索」使用当前模型。');
    } finally { setOpening(false); }
  }

  return <main className={styles.lesson} aria-labelledby="lesson-title" data-cover={step===0||undefined} data-answered={!!guess||undefined}>
    <nav className={styles.progress} aria-label="入门课进度">
      {chapters.map(({name},index)=><button key={name} disabled={index>reached || (index>0 && !ready)}
        aria-current={step===index?'step':undefined} data-past={index<step||undefined}
        onClick={()=>navigate(index)}>
        <span>{index<step?<Check size={15}/>:index+1}</span>{name}
      </button>)}
    </nav>
    <section className={styles.page}>
      {step===0 && <div className={styles.artwork} aria-hidden="true"><img src={seasons} alt="" fetchPriority="high"/></div>}
      <div className={styles.content}>
      <div className={styles.chapter}><GraduationCap size={17}/>入门第一课<span>·</span>{step===0?'四季接龙':(step+1)+' / '+chapters.length}</div>
      <h1 ref={title} tabIndex={-1} id="lesson-title">{step===0?<>下一个字，<br/>你和 <em>AI</em> 猜得一样吗？</>:chapter.title}</h1>
      {step===0 && <Guess guess={guess} onGuess={choose}/>}
      {guess && !baseline && <div className={styles.pending}>
        {busy && <span role="status">{message}</span>}
        {error && <p role="alert">{error}</p>}
        {!busy && <button onClick={()=>void prepareSeasonExperiment()}><RotateCcw size={15}/>重新读取示例</button>}
      </div>}
      {baseline && (step===1 || step===2) &&
        <TokenLab data={baseline.before} attention={step===2} selected={selected} onSelect={setSelected}/>}
      {baseline && step===3 && <PredictionLab baseline={baseline}/>}
      {baseline && step===4 && <TrainingLab baseline={baseline}/>}
      {result && step===5 && <Suspense fallback={<p role="status">正在打开模型…</p>}>
        <PracticeMap active={active} result={result} onInspect={explore}/>
      </Suspense>}
      {openError && <p role="alert">{openError}</p>}
      {(step>0 || ready) && <footer className={styles.actions}>
        {step>0 && <button className={styles.back} disabled={opening} onClick={()=>navigate(step-1)}>
          <ArrowLeft size={16}/>上一步</button>}
        {step===5 ? <button className={styles.explore} onClick={()=>void explore()} disabled={opening}>
          {opening?'正在打开…':'用练过的模型自由探索'}<ChevronRight size={16}/>
        </button> : canAdvance && <button className="primary" onClick={()=>navigate(step+1)}>
          {chapter.next}<ArrowRight size={17}/></button>}
      </footer>}
      </div>
    </section>
  </main>;
}
