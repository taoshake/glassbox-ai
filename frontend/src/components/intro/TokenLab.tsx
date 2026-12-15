import { lazy, Suspense, useEffect, useState } from 'react';
import { api } from '../../api/client';
import type { MatmulResult } from '../../types/api';
import { ArrowDown, Check, Cuboid, LockKeyhole, MousePointerClick } from 'lucide-react';
import type { Observation } from '../common/seasonExperiment';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { KatexFormula } from '../common/KatexFormula';
import { largestChange, percent, repeatedTokens, rowOf } from './lessonData';
import styles from './FirstLesson.module.css';

const ClassroomMath=lazy(()=>import('./ClassroomMath'));

function VectorStrip({label,row,limit,position,onPick}:{
  label:string; row:Float32Array; limit:number; position:number; onPick:(i:number)=>void;
}) {
  return <div className={styles.strip}>
    <span>{label}</span>
    <div className={styles.cells} role="group" aria-label={label+'的向量'}>
      {Array.from(row,(value,index)=><button key={index} type="button" onClick={()=>onPick(index)}
        aria-label={`${label}，第 ${index+1} 个数，${exactScalar(value)}`}
        aria-pressed={position===index} title={`第 ${index+1} 个数 · ${exactScalar(value)}`}
        style={{backgroundColor:`rgba(${value<0?'206,83,26':'25,93,207'},${limit ? Math.abs(value)/limit : 0})`}}/>)}
    </div>
    <output title={exactScalar(row[position])}>{formatScalar(row[position],5)}</output>
  </div>;
}

export function VectorPair({first,second,labels,initial=0}:{
  first:Float32Array;second:Float32Array;labels:[string,string];initial?:number;
}) {
  const [index,setIndex] = useState(initial);
  const limit = Math.max(...first.map(Math.abs),...second.map(Math.abs));
  return <div className={styles.vectors}>
    <div className={styles.stripTitle}>
      <span>每格是一个数，点格子可比较</span>
      <span>第 {index+1} 个数</span>
    </div>
    <VectorStrip label={labels[0]} row={first} limit={limit} position={index} onPick={setIndex}/>
    <VectorStrip label={labels[1]} row={second} limit={limit} position={index} onPick={setIndex}/>
    <small>橙色为负，蓝色为正。颜色越深，离零越远。</small>
  </div>;
}

function OneCalculation({data,focus}:{data:Observation;focus:number}) {
  const [result,setResult]=useState<MatmulResult>();
  const [error,setError]=useState(false);
  const [attempt,retry]=useState(0);
  useEffect(()=>{
    let current=true;
    const op=data.trace.ops.find(item=>item.op_type==='attn.pv_matmul' && item.layer_idx===0);
    if (!op) { setError(true); return; }
    api.provenance(data.trace.trace_id,op.op_id,{output_coord:[0,focus,0],output_slot:op.outputs[0].slot})
      .then(value=>{
        if (!current) return;
        if (value.kind==='matmul') setResult(value);
        else setError(true);
      }).catch(()=>{if (current) setError(true);});
    return ()=>{current=false;};
  },[data,focus,attempt]);
  if (error) return <p role="alert">暂时读不到这一步的计算。<button onClick={()=>{setError(false);retry(n=>n+1);}}>重新读取</button></p>;
  if (!result) return <p role="status">正在读取各位置的贡献…</p>;
  return <div className={styles.math}>
    <p>从第 {focus+1} 格往回看。每个位置 j 提供一个数 V，乘上它分到的份额 P，再把乘积相加。下面用小数写份额，1 就是 100%。</p>
    <KatexFormula latex={String.raw`O_{i,0}=\sum_j P_{ij}V_{j,0}`}/>
    <table><thead><tr><th>位置</th><th>份额</th><th>提供的数</th><th>乘积</th></tr></thead>
      <tbody>{data.tokens.map((token,i)=><tr key={i}>
        <th>{i+1} · {token.display}</th>
        {[result.a_values[i],result.b_values[i],result.products[i]].map((v,j)=>
          <td key={j} title={typeof v==='number'?exactScalar(v):undefined}>{formatScalar(v,5)}</td>)}
      </tr>)}</tbody>
    </table>
    <p>这个头在位置 i 的第一个输出分量是 <b>{formatScalar(result.output_value,6)}</b>。表中数字经过四舍五入。各头的结果还要合并、投影，再与原向量相加。</p>
  </div>;
}

export function TokenLab({data,attention,selected,onSelect}:{
  data:Observation; attention:boolean; selected:number; onSelect:(index:number)=>void;
}) {
  const {tokens,width,embeddings,vectors}=data;
  const pair = repeatedTokens(data);
  const [showMath,setShowMath]=useState(false);
  const [spatial,setSpatial]=useState(false);
  const [first,last] = pair ?? [0,tokens.length-1];
  const focus = selected<0 ? first : selected;
  const other = focus===first ? last : first;
  const sameToken = tokens[focus].id===tokens[other].id;
  const weights = rowOf(data.attention[0],tokens.length,focus);
  const vector = (i:number)=> rowOf(attention ? vectors : embeddings,width,i);
  const left = vector(Math.min(focus,other)), right = vector(Math.max(focus,other));
  const changed = left.some((value,i)=>value!==right[i]);
  const name = (i:number)=>`第 ${i+1} 格「${tokens[i].display}」`;
  return <>
    <p className={styles.lead}>{attention
      ? '当前位置能从前面各处取多少信息？模型会给各位置分配不同的份额，这就是注意力。'
      : `模型把输入切成 ${tokens.length} 块，每块叫一个“词元”。一个词元可以是标点、一个字，也可以包含几个字。`}</p>
    <div className={styles.demo}>
      <div className={styles.hint}><MousePointerClick size={16}/>{pair
        ? `点第 ${other+1} 格的「${tokens[other].display}」，与当前选中的第 ${focus+1} 格对比`
        : '点另一个词元，比较它们的数字'}</div>
      <div className={styles.tokens} style={{gridTemplateColumns:`repeat(${tokens.length},minmax(0, 1fr))`}}>
        {tokens.map((token,i)=><button key={i} onClick={()=>onSelect(i)}
          data-paired={i===other && sameToken || undefined} aria-label={name(i)} aria-pressed={i===focus}>
          <b>{token.display}</b>
          {attention ? (i>focus ? <small><LockKeyhole size={12}/>未读</small> :
            <small title={exactScalar(weights[i])}>{percent(weights[i])}</small>)
            : <small>编号 {token.id}</small>}
          {attention && <i className={styles.meter}><i style={{width:weights[i]*100+'%'}}/></i>}
        </button>)}
      </div>
      {attention ? <p className={styles.explain}>
        <b>{name(focus)}</b> 能读到前 {focus+1} 格，包括自己。
        这里显示第 1 层第 1 个注意力头的分配结果，所有份额合计约 100%。
        {focus<tokens.length-1 && '右边还没读到的词元分到 0。'}
      </p> : <p className={styles.explain}>
        <b>{name(focus)}</b> 的编号是 {tokens[focus].id}。用这个编号去表里查，得到一排 {width} 个数。这一排数就叫<b>向量</b>。
      </p>}
      <button type="button" className={styles.seeMath} onClick={()=>setSpatial(true)}>
        <Cuboid size={16}/>{attention?'看 3D 动画，试着把箭头加起来':'看 3D 动画，跟着编号找向量'}
      </button>
      {spatial&&<Suspense fallback={<p role="status">正在准备运算…</p>}>
        <ClassroomMath trace={data.trace} attention={attention} focus={focus} close={()=>setSpatial(false)}/>
      </Suspense>}
      {!attention && <details className={styles.calc}>
        <summary>用公式看这次查表</summary>
        <div className={styles.math}>
          <KatexFormula latex={String.raw`x_{t,d}=E_{i_t,d}`}/>
          位置 t 的词元编号是 {tokens[focus].id}。E 是嵌入表，d 是分量编号。取第一个分量（编号 0），
          就是 E[{tokens[focus].id}, 0]，本次读数为 <b>{formatScalar(embeddings[focus*width],6)}</b>。
        </div>
      </details>}
      {attention && <details className={styles.calc} onToggle={event=>setShowMath(event.currentTarget.open)}>
        <summary>这些份额怎么用？拆开一个数看看</summary>
        {showMath && <OneCalculation key={focus} data={data} focus={focus}/>}
      </details>}
      <ArrowDown className={styles.down} size={18}/>
      <strong>{attention?'经过第 1 层后':'刚查表时'}</strong>
      <VectorPair key={`${attention}/${Math.min(focus,other)}/${Math.max(focus,other)}`}
        first={left} second={right} labels={[name(Math.min(focus,other)),name(Math.max(focus,other))]}
        initial={largestChange(left,right)}/>
    </div>
    <p className={styles.insight}><Check size={18}/><span>{sameToken && attention && changed
      ? '两个逗号开始时完全一样。经过第一层，位置和前文的差异已经体现在向量里。默认框出差距最大的分量，也可以点别的格子比较。'
      : sameToken && !attention && !changed
        ? '两个逗号的编号相同，查到的整排数字也相同。接下来，模型怎么区分它们？'
        : attention ? '注意力按份额汇集各位置的信息。这里的百分比表示信息怎么混合，下一步才计算接哪个词的概率。'
        : '每个编号对应表中的一行。再点两个相同的标点，看看查出的向量是否相同。'}</span></p>
  </>;
}
