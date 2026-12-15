import { memo } from 'react';
import { KatexFormula } from '../common/KatexFormula';
import { exactScalar } from '../common/ScalarFormat';
import { paintMath, type Palette } from './drawing';
import { short } from './lessonData';
import type { Flow, Ink, Lesson, LessonData, Scalar, Selection, Vectors } from './spatialTypes';
import styles from './Equation.module.css';

function number(v:Scalar,ink:Ink,parens=false) {
  if(typeof v==='string')return null;
  const text=short(v,5).replace(/-/g,'−');
  return <b style={{color:'var(--'+ink+')'}} title={exactScalar(v)}>{parens&&v<0?'('+text+')':text}</b>;
}

function vectorCalculation(scene:Vectors,phase:number,d:number) {
  const [a,b]=scene.terms;
  const axis=scene.axes.indexOf(String(d));
  const r=scene.result.value[Math.max(0,axis)];
  if(scene.mode==='weight'){
    const target=scene.terms.find(t=>t.key===scene.active)!;
    const x=target.value[0],w=target.factor!,wx=target.product![0];
    if(phase===0)return <>位置 {target.key!+1} 提供 {number(x,target.ink)}</>;
    if(phase===1)return <>{number(w,'lilac')} × {number(x,target.ink,true)} ≈ {number(wx,'mint')}</>;
    return <>这一项 {number(wx,'mint')}<i/>全部求和 ≈ {number(r,'gold')}</>;
  }
  if(scene.mode==='add'){
    if(phase===0)return <>{a.name} {number(a.value[0],a.ink)}<i/>{b.name} {number(b.value[0],b.ink)}</>;
    return <>{number(a.value[0],a.ink)} + {number(b.value[0],b.ink,true)} {phase===2&&<>≈ {number(r,'gold')}</>}</>;
  }
  if(scene.mode==='normalize')return <>{number(a.value[0],'cyan')} → {number(scene.intermediate!.value[0],'pink')} → {number(r,'gold')}</>;
  if(scene.mode==='rotate')return <>{number(a.value[Math.max(0,axis)],a.ink)}<i/>转角 {number(scene.angle!,'pink')} 弧度<i/>{number(r,'gold')}</>;
  return <>编号 {scene.lookup?.id}<i/>分量 {d} 为 {number(r,'gold')}</>;
}

function flowCalculation(scene:Flow,kind:Lesson['kind']){
  const k=scene.indices.indexOf(scene.active);
  if(k===-1)return null;
  const terms=scene.columns.map(c=>number(c.values[k],c.ink));
  const [a,b,c,d]=terms;
  if(kind==='projection'||kind==='match')return <>{a} × {number(scene.columns[1].values[k],'pink',true)} ≈ {c}</>;
  if(kind==='gate')return <>{b} × {number(scene.columns[2].values[k],'mint',true)} ≈ {d}</>;
  if(kind==='attention')return <>{a} → {b} → {c} → {d}</>;
  if(kind==='sampling')return <>原概率 {a}<i/>最终概率 {d}</>;
  if(kind==='loss')return <>−ln({b}) ≈ {c}</>;
  if(kind==='gradient')return <>目标概率 {b}<i/>目标项梯度 {c}</>;
  if(kind==='update')return <>{b} + {number(scene.columns[2].values[k],'mint',true)} ≈ {d}</>;
  if(kind==='experts')return <>这一项 {b} × {number(scene.columns[2].values[k],'mint',true)}</>;
  if(kind==='shape')return <>来自 {a}<i/>目标 {c}</>;
  return <>左侧 {a??'—'}<i/>右侧 {b??'—'}</>;
}

/** Show only values from the trace or its returned decomposition. Interpolated
 * animation positions never appear in a numerical substitution. */
export const Substitution=memo(function Substitution({data,lesson,phase,p}:{
  data:LessonData; lesson:Lesson; phase:number;p:Selection;
}) {
  const s=data.scene;
  const index=s.kind==='vectors'?null:s.indices.indexOf(s.active);
  const label=index===null?'分量 '+p.dim:s.kind==='flow'&&s.choose==='key'?s.labels[index]:
    s.kind==='flow'&&s.choose==='token'?s.labels[index]:s.kind==='flow'&&s.choose==='term'&&!['match','projection'].includes(lesson.kind)?s.labels[index]:
    '分量 '+(s.kind==='flow'?s.active:p.dim);
  return <div className={styles.substitution}>
    <span>{label}</span>
    {s.kind==='vectors'?vectorCalculation(s,phase,p.dim):flowCalculation(s,lesson.kind)}
  </div>;
});

export const VectorNumbers=memo(function VectorNumbers({scene,phase,palette}:{
  scene:Vectors;phase:number;palette:Palette;
}){
  const selected=scene.terms.find(t=>t.key===scene.active)??scene.terms[0];
  const current=phase===2 ? scene.result :
    scene.mode==='weight'&&phase===1 ? {...selected,symbol:'C'+(selected.key!+1),name:'加权后的贡献',value:selected.product!,ink:'mint' as const} :
    scene.mode==='add' ? scene.terms[phase] :
    scene.mode==='normalize'&&phase===1 ? scene.intermediate! : selected??scene.result;
  const terms=scene.axes.map((_,i)=>short(current.value[i],4).replace(/e([+-]?\d+)/,'\\!\\times\\!10^{$1}'));
  const formula='\\textcolor{'+current.ink+'}{'+current.symbol.replace(/(\d+)/,'_{$1}').replace('′',"^{\\prime}")+'}\\approx\\begin{bmatrix}'+terms.join('\\\\')+'\\end{bmatrix}';
  return <div className={styles.inset} aria-label="当前箭头的数值">
    <span style={{color:palette[current.ink]}}>{current.name}</span>
    <KatexFormula latex={paintMath(formula,palette)}/>
    <small>分量 {scene.axes.join('、')}</small>
  </div>;
});
