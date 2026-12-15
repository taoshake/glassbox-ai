import { memo, useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { ArrowLeft, ArrowUpRight, ChevronLeft, ChevronRight, LocateFixed, Pause, Play, RefreshCcw, Sigma } from 'lucide-react';
import { KatexFormula } from '../common/KatexFormula';
import type { DragMode } from '../common/CameraGestures';
import { exactScalar } from '../common/ScalarFormat';
import { SpatialCanvas } from './SpatialCanvas';
import { Substitution, VectorNumbers } from './Equation';
import { focusFactor,normLens } from './vectorScene';
import { chapterIndex, chapterTimes, darkColors, lightColors, paintMath } from './drawing';
import { bound, initialLesson, mathLessons, normalizeSelection, output, startingSelection,stepLabel } from './lessons';
import { readLesson } from './readLesson';
import { intRange, short } from './lessonData';
import type { Axis, Lesson, LessonData, MathSource, Scalar, Selection } from './spatialTypes';
import styles from './SpatialLesson.module.css';

interface Props {
  source:MathSource;
  tools:ReactNode;
  revision:number;
  night:boolean;
  dragMode:DragMode;
  reducedMotion:boolean;
  close:()=>void;
}
const exact=(v:Scalar)=>typeof v==='number'?exactScalar(v):v;
const MathLine=memo(KatexFormula);
const duration=12000;

function usePlayback(id:string, ready:boolean,reducedMotion:boolean) {
  const [time,setTime]=useState(0);
  const [playing,setPlaying]=useState(!reducedMotion);
  const [speed,setSpeed]=useState(1);
  const position=useRef(0);
  const seek=useCallback((t:number)=>{
    setPlaying(false);
    position.current=t;
    setTime(t);
  },[]);
  useEffect(()=>{
    const hide=()=>{if(document.hidden)setPlaying(false);};
    document.addEventListener('visibilitychange',hide);
    return ()=>document.removeEventListener('visibilitychange',hide);
  },[]);
  useEffect(()=>{if(reducedMotion)setPlaying(false);},[reducedMotion]);
  useEffect(()=>{
    if(!ready || !playing)return;
    let last=performance.now(),request=0;
    const tick=(now:number)=>{
      const delta=now-last;
      if(delta>=1000/30) {
        last=now;
        position.current=Math.min(1,position.current+Math.min(delta,120)*speed/duration);
        setTime(position.current);
        if(position.current===1){setPlaying(false);return;}
      }
      request=requestAnimationFrame(tick);
    };
    request=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(request);
  },[playing,speed,id,ready]);
  const toggle=()=>{
    if(!playing && time>=1){position.current=0;setTime(0);}
    setPlaying(value=>!value);
  };
  return {time,seek,playing,toggle,speed,setSpeed,pause:()=>setPlaying(false)};
}

function IndexInput({name,max,value,change}:{name:string;max:number;value:number;change:(n:number)=>void}){
  const [draft,setDraft]=useState<string>();
  return <label>{name}<input aria-label={name} type="number" min={0} max={max} value={draft??String(value)}
    title={'编号 0 至 '+max} onChange={e=>{
      const index=e.currentTarget.valueAsNumber;
      if(Number.isInteger(index)&&index>=0&&index<=max) {setDraft(undefined);change(index);}
      else setDraft(e.currentTarget.value);
    }} onBlur={()=>setDraft(undefined)} onKeyDown={e=>{if(e.key==='Enter')e.currentTarget.blur();}}/></label>;
}

function Coordinates({source,lesson,p,terms,choose,onParam}:{
  source:MathSource;lesson:Lesson;p:Selection;terms?:number;choose:(axis:Axis,n:number)=>void;onParam:(name:string)=>void;
}) {
  const trace='trace' in source?source.trace:undefined;
  const training='training' in source?source.training:undefined;
  const tokens=(trace??training!).tokens;
  const sourceWord=lesson.kind==='match'||lesson.kind==='values'||lesson.kind==='attention';
  const labels=(i:number)=><option key={i} value={i}>{i+1} · {tokens[i].display}</option>;
  const heads=lesson.heads;
  const kv=lesson.op&&trace&&output(trace,lesson.op).axis_names[0]==='kv_head';
  const vocab=lesson.candidate&&trace ? output(trace,lesson.op!).shape.at(-1) : undefined;
  return <div className={styles.coordinates}>
    {lesson.kind==='update' && training && <label className={styles.parameter}>参数
      <select value={'parameter' in source?source.parameter:undefined} aria-label="选择更新参数" onChange={e=>onParam(e.target.value)}>
        {training.adamw_params.map(param=><option key={param.param_name}>{param.param_name}</option>)}
      </select></label>}
    {lesson.tokens && <label>{sourceWord?'查询词元':'词元位置'}
      <select aria-label={sourceWord?'查询词元':'词元位置'} value={p.token} onChange={e=>choose('token',+e.target.value)}>
        {lesson.tokens.map(labels)}</select></label>}
    {sourceWord && <label>来源词元<select aria-label="来源词元" value={p.key} onChange={e=>choose('key',+e.target.value)}>
      {tokens.map((_,i)=>labels(i))}</select></label>}
    {heads!=null&&<label>{kv?'键值组':'注意力头'}<select aria-label={kv?'键值组':'注意力头'} value={p.head} onChange={e=>choose('head',+e.target.value)}>
      {intRange(heads).map(i=><option key={i} value={i}>第 {i+1} 个</option>)}</select></label>}
    {lesson.rows!=null && <IndexInput name="参数行号" value={p.row} max={lesson.rows-1} change={n=>choose('row',n)}/>}
    {lesson.width!=null && <IndexInput name={lesson.kind==='projection'?'输出分量':'分量编号'} value={p.dim}
      max={lesson.width-1} change={n=>choose('dim',n)}/>}
    {vocab && <IndexInput name="候选编号" value={p.row} max={vocab-1} change={n=>choose('row',n)}/>}
    {terms && <IndexInput name={lesson.kind==='experts'?'入选序号':lesson.kind==='sampling'?'图中行号':'相乘分量'}
      value={bound(p.term,terms)} max={terms-1} change={n=>choose('term',n)}/>}
  </div>;
}

function Readings({data,choose,inspect,locate,night,p}:{
  data:LessonData;choose:(axis:Axis,n:number)=>void;inspect?:()=>void;locate?:()=>void;night:boolean;p:Selection;
}){
  const [exactValues,setExactValues]=useState(false);
  const palette=night?darkColors:lightColors;
  return <>
    <div className={styles.rowTitle}>
      <strong>{data.scene.kind==='vectors'?'所选分量 '+p.dim:'当前读数'}</strong>
      <button type="button" aria-pressed={exactValues} onClick={()=>setExactValues(!exactValues)}>
        {exactValues?'收起精度':'完整精度'}</button>
    </div>
    <div className={styles.facts}>
      {data.facts.map((f,i)=>{
        const value=exactValues?exact(f.value):short(f.value,6);
        const content=<><span><i style={{background:palette[f.ink??'faint']}}/>{f.label}</span>
          <b title={exact(f.value)} style={f.highlight?{color:palette[f.ink??'ink']}:undefined}>{value}</b></>;
        return f.choose?<button key={i} type="button" aria-pressed={p[f.choose.axis]===f.choose.index}
          onClick={()=>choose(f.choose!.axis,f.choose!.index)}>{content}</button>:
          <div key={i} data-main={f.highlight||undefined}>{content}</div>;
      })}
      {exactValues&&data.precision?.map(f=><div key={f.label}><span>{f.label}</span><b>{exact(f.value)}</b></div>)}
    </div>
    <p className={styles.note}>{data.note}</p>
    <div className={styles.links}>
      {locate&&<button type="button" className={styles.inspect} onClick={locate}><LocateFixed size={14}/>在模型中定位</button>}
      {inspect&&<button type="button" className={styles.inspect} onClick={inspect}>在原运算中查看 <ArrowUpRight size={14}/></button>}
    </div>
  </>;
}

export default function SpatialLesson({source:original,night,revision,dragMode,reducedMotion,tools,close}:Props){
  const [parameter,setParameter]=useState('training' in original?original.parameter:undefined);
  const source=useMemo(()=>('training' in original ? {...original,parameter} : original),[original,parameter]);
  const lessons=useMemo(()=>mathLessons(source),[source]);
  const initial=initialLesson(source,lessons);
  const [id,setId]=useState(initial?.id??'');
  const lesson=lessons.find(l=>l.id===id)??initial;
  const [saved,setSaved]=useState<Selection>(()=>lesson?startingSelection(source,lesson):{token:0,key:0,term:0,head:0,dim:0,row:0});
  const p=useMemo(()=>lesson?normalizeSelection(source,lesson,saved):saved,[source,lesson,saved]);
  const [attempt,retry]=useState(0);
  const [auto,setAuto]=useState(!reducedMotion);
  const [manual,setManual]=useState(false);
  const [frameRevision,reframe]=useState(0);
  const request=useMemo(()=>({lesson,p,attempt,source}),[lesson,p,attempt,source]);
  const [read,setRead]=useState<{request:typeof request;data?:LessonData;error?:string}>();
  const active=request===read?.request?read:undefined;
  const data=active?.data;
  const side=useRef<HTMLElement>(null);
  const deck=useRef<HTMLDivElement>(null);
  useEffect(()=>{
    const el=deck.current;
    if(!el)return;
    el.focus({preventScroll:true});
    const panel=el.closest('section');
    if(!panel||el.closest('dialog')||document.fullscreenElement||panel.hasAttribute('popover'))return;
    const bounds=panel.getBoundingClientRect();
    if(bounds.top<65||bounds.bottom>window.innerHeight)panel.scrollIntoView({block:'start'});
  },[]);
  const {playing,time,seek,pause,toggle,speed,setSpeed}=usePlayback(id,!!data,reducedMotion);
  const phase=chapterIndex(time);
  const palette=night?darkColors:lightColors;
  useEffect(()=>{
    if(!lesson)return;
    const controller=new AbortController();
    const {signal}=controller;
    // A development StrictMode mount can be cancelled before its first request.
    Promise.resolve().then(()=>readLesson(source,lesson,p,signal)).then(next=>{
      if(signal.aborted)return;
      setRead({request,data:next});
    }).catch(err=>{
      if(!signal.aborted)setRead({request,error:err instanceof Error&&/[\u4e00-\u9fa5]/.test(err.message)?err.message:'读取运算失败，请确认记录仍可用。'});
    });
    return ()=>controller.abort();
  },[request]);
  useEffect(()=>{side.current?.scrollTo({top:0});},[id]);
  useEffect(()=>{setManual(false);},[id,revision]);
  if(!lesson)return <div role="status" className={styles.empty}>这个位置没有对应的运算记录。<button type="button" onClick={close}>返回结构</button></div>;
  const index=lessons.indexOf(lesson), step=data?.steps[phase];
  const groups=[...new Set(lessons.map(l=>l.group))];
  function choose(axis:Axis,index:number){
    pause();
    if(axis==='term'&&data?.termCount)index=bound(index,data.termCount);
    setSaved(s=>s[axis]===index?s:{...s,[axis]:index});
  }
  function move(next:Lesson){
    if(!next)return;
    seek(0);
    setId(next.id);
    setSaved(s=>({...s,token:p.token,term:0,
      dim:next.kind==='rotation' && s.dim>=(next.width??0)?0:s.dim}));
  }
  const inspect='trace' in source?source.inspect:undefined;
  const locate='trace' in source?source.locate:undefined;
  const nearby=['match','attention','values'].includes(lesson.kind)
    ? lessons.filter(l=>l.layer===lesson.layer&&['match','attention','values'].includes(l.kind)):[];
  const point=data?.target&&locate?()=>{pause();locate(data.target!.id,data.target!.coord,p);}:undefined;
  const last=read?.data;
  const open=data?.target&&inspect?()=>{pause();inspect(data.target!.id,data.target!.coord);}:undefined;
  return <div ref={deck} className={styles.deck} tabIndex={-1} role="region" aria-label="三维公式演示" data-kind={lesson.kind}
    onKeyDown={e=>{
      if(e.target!==e.currentTarget||e.altKey||e.ctrlKey||e.metaKey||!data)return;
      if(e.key===' '){e.preventDefault();toggle();}
      if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
        e.preventDefault();seek(chapterTimes[bound(phase+(e.key==='ArrowLeft'?-1:1),3)]);
      }
    }}
    style={Object.fromEntries(Object.entries(palette).map(([key,value])=>['--'+key,value])) as CSSProperties}
    data-current-step={lesson.op?.op_index} data-phase={phase} data-theme={night?'dark':'light'}>
    <div className={styles.top}>
      <div className={styles.origin}>
        <button type="button" onClick={close} className={styles.return}><ArrowLeft size={15}/>
          {'trace' in source && source.classroom ? '返回课堂':'返回结构'}</button>
        <div className={styles.lessonSelect}>
          <button type="button" title="上一段运算" aria-label="上一段运算" disabled={index===0} onClick={()=>move(lessons[index-1])}><ChevronLeft size={16}/></button>
          <select aria-label="选择三维运算" value={lesson.id} onChange={e=>move(lessons.find(l=>l.id===e.target.value)!)}>
            {groups.map(group=><optgroup key={group} label={group}>{lessons.filter(l=>l.group===group)
              .map(l=><option key={l.id} value={l.id}>{l.group} · {l.name.split(' (')[0]}</option>)}</optgroup>)}
          </select>
          <button type="button" title="下一段运算" aria-label="下一段运算" disabled={index===lessons.length-1} onClick={()=>move(lessons[index+1])}><ChevronRight size={16}/></button>
        </div>
      </div>
      {nearby.length===3&&<div className={styles.sequence} role="group" aria-label="注意力三段演示">
        {nearby.map((l,i)=><button type="button" key={l.id} aria-pressed={l.id===id}
          onClick={()=>{if(l!==lesson)move(l);}}>{['点积打分','分配权重','加权求和'][i]}</button>)}
      </div>}
      {tools}
    </div>
    <div className={styles.layout}>
      <div className={styles.view} aria-busy={!active}>
        <div className={styles.headline}>
          <div className={styles.symbol}><Sigma size={18}/> 3D 公式</div>
          {step&&<MathLine latex={paintMath(step.formula,palette)}/>}
          {lesson.op&&'trace' in source&&<span>{stepLabel(lesson,source.trace)}</span>}
        </div>
        <div className={styles.board} data-hidden={!data||undefined} data-vector={last?.scene.kind==='vectors'||undefined}>
          {data?.scene.kind==='vectors'&&<VectorNumbers scene={data.scene} phase={phase} palette={palette}/>}
          {last&&read.request.lesson&&<SpatialCanvas scene={last.scene} time={time} lessonKey={read.request.lesson.id}
            dragMode={dragMode} night={night} revision={revision+frameRevision} choose={choose}
            follow={auto&&!manual} onManual={()=>{pause();if(last.scene.kind==='vectors' && last.scene.mode==='weight')setManual(true);}}/>}
          {!data && <div className={styles.empty} role={active?.error?'alert':'status'}>
            {active?.error?<>{active.error}<button type="button" onClick={()=>retry(n=>n+1)}><RefreshCcw size={14}/>重新读取</button></>:'正在读取本次运算…'}
          </div>}
        </div>
        {data?<Substitution data={data} lesson={lesson} phase={phase} p={p}/>:<div/>}
        <div className={styles.axes}>
          {data?.scene.kind==='vectors'?<span>空间坐标取自分量 {data.scene.axes.join('、')}</span>:
            <span>{data?.scene.choose?'点一行看它参与的运算':'按分量编号查看'}</span>}
          {data?.scene.kind==='vectors'&&focusFactor(data.scene)>1&&<label title="自动调整画面倍率，所选分量仍显示实际读数。">
            <input type="checkbox" checked={auto&&!manual} onChange={e=>{
              setAuto(e.target.checked);setManual(false);reframe(n=>n+1);
            }}/>{data.scene.mode==='normalize'?'放大输入'+(auto&&!manual?' · '+short(normLens(data.scene,time),3)+'×':''):'加权后放大'}
          </label>}
          <span>{dragMode==='pan'?'拖动平移 · Shift 拖动旋转':'拖动旋转 · 右键平移'} · 滚轮缩放</span>
        </div>
        <div className={styles.player}>
          <button type="button" disabled={!data} onClick={toggle} className={styles.play} aria-label={playing?'暂停演算':time>=1?'重播演算':'播放演算'}>
            {playing?<Pause size={15}/>:time>=1?<RefreshCcw size={15}/>:<Play size={15}/>}
            {playing?'暂停':time>=1?'重播':'播放'}</button>
          <div className={styles.scrub}>
            <div className={styles.chapters} role="group" aria-label="运算分解">
              {data?.steps.map((part,i)=><button key={i} type="button" aria-current={phase===i?'step':undefined}
                onClick={()=>seek(chapterTimes[i])}><i>{i+1}</i>{part.title}</button>)}
            </div>
            <input type="range" min={0} max={1000} value={Math.round(time*1000)} aria-label="演算进度" disabled={!data}
              aria-valuetext={step?.title+' · '+Math.round(time*100)+'%'} onChange={e=>seek(e.currentTarget.valueAsNumber/1000)}
              style={{backgroundImage:'linear-gradient(90deg,var(--signal) '+time*100+'%,var(--hairline) 0)'}}/>
          </div>
          <select aria-label="演算速度" title="调整观看速度" value={speed} onChange={e=>setSpeed(+e.target.value)}>
            {[.5,1,1.5,2].map(v=><option value={v} key={v}>{v}×</option>)}
          </select>
        </div>
      </div>
      <aside ref={side} className={styles.side} aria-label="公式与记录读数">
        <h3>{data?.question??lesson.name}</h3>
        <p className={styles.insight} aria-live="polite">{step?.insight}</p>
        <Coordinates key={lesson.id} source={source} lesson={lesson} p={p} terms={data?.termCount??(read?.request.lesson===lesson?read.data?.termCount:undefined)}
          choose={choose} onParam={v=>{pause();setParameter(v);}}/>
        {data&&<Readings data={data} choose={choose} night={night} p={p} inspect={open} locate={point}/>}
      </aside>
    </div>
  </div>;
}
