import { useEffect, useMemo, useState } from 'react';
import { fetchTensorSlice } from '../../api/client';
import type { OpRecord, TraceSummary } from '../../types/api';
import { exactScalar } from './ScalarFormat';
import styles from './LayerCalculation.module.css';

export function residualPair(trace: TraceSummary, layer: number) {
  function operands(kind: string) {
    const op = trace.ops.find(o=>o.layer_idx===layer && o.op_type===kind);
    if (!op) return;
    const lhs = op.inputs.find(slot=>slot.slot==='lhs');
    const rhs = op.inputs.find(slot=>slot.slot==='rhs');
    const ids = [lhs?.tensor_id, rhs?.tensor_id, op.outputs[0]?.tensor_id];
    if (!ids.every((id): id is string => !!id && trace.tensors[id]?.axis_names.join() === 'token,hidden')) return;
    const {shape} = trace.tensors[ids[0]];
    if (shape[0]!==trace.tokens.length || !shape[1] || !ids.every(id=>trace.tensors[id].shape.join()===shape.join())) return;
    return {op,ids,width:shape[1]};
  }
  const attention=operands('residual.add_attn');
  const feed=operands('residual.add_mlp');
  if (!attention || !feed || attention.width!==feed.width || !trace.tokens.length) return;
  return [attention,feed];
}

type OpenStep = (op:OpRecord, coordinate:number[])=>void;
interface Props {
  trace:TraceSummary;
  layer:number;
  token:number;
  onToken:(token:number)=>void;
  initialDimension?:number;
  onDimension?:(dim:number)=>void;
  onOpen?:OpenStep;
}

export function LayerCalculation({trace,layer,token,onToken,onOpen,initialDimension=0,onDimension}:Props) {
  const pair=useMemo(()=>residualPair(trace,layer),[trace,layer]);
  const [column,setColumn]=useState(initialDimension);
  const [draft,setDraft]=useState(String(initialDimension));
  const [full,setFull]=useState(false);
  const width=pair?.[0].width ?? 0;
  const dim=Math.min(column,width-1);
  const position=Math.min(token,trace.tokens.length-1);
  const [attempt,retry]=useState(0);
  const request=useMemo(()=>({pair,position,attempt}),[pair,position,attempt]);
  const [loaded,setLoaded]=useState<{request:typeof request;rows?:Float32Array[];error?:boolean}>();
  useEffect(()=>{
    if (!pair) return;
    let current=true;
    // Load just the two recorded additions for one token. The intermediate
    // output is normally also the second input, so the slice cache shares it.
    Promise.all(pair.flatMap(step=>step.ids.map(id=>fetchTensorSlice(id,{fixed_axes:[position]}))))
      .then(slices=>{
        if (!current) return;
        if (slices.some(s=>s.data.length!==width)) throw new Error('切片宽度不一致');
        setLoaded({request,rows:slices.map(s=>s.data)});
      }).catch(()=>{if(current)setLoaded({request,error:true});});
    return ()=>{current=false;};
  },[request,pair,position,width]);
  if (!pair) return <p>这条记录缺少可配对的残差输入，可以在步骤目录里分别查看两次相加。</p>;
  const content=loaded?.request===request ? loaded : undefined;
  return <section className={styles.calculation} aria-label="本层两次相加的真实读数">
    <div className={styles.coordinates}>
      <label>词元<select value={position} onChange={e=>onToken(+e.target.value)}>
        {trace.tokens.map((t,i)=><option key={i} value={i}>第 {i+1} 个 · {t.display}</option>)}
      </select></label>
      <label>分量编号<input type="number" min={0} max={width-1} value={draft}
        onChange={e=>{
          setDraft(e.target.value);
          const n=e.currentTarget.valueAsNumber;
          if (Number.isInteger(n) && n>=0 && n<width) {setColumn(n);onDimension?.(n);}
        }}
        onBlur={()=>setDraft(String(dim))} onKeyDown={e=>{if(e.key==='Enter')e.currentTarget.blur();}}/></label>
    </div>
    <div className={styles.precision}>
      <small>编号 0 至 {width-1}{!full && " · 6 位有效数字"}</small>
      <label><input type="checkbox" checked={full} onChange={e=>setFull(e.target.checked)}/>完整数值</label>
    </div>
    {content?.error ? <div role="alert">读数失败，请检查本次记录。<button onClick={()=>retry(a=>a+1)}>重试</button></div> :
      !content?.rows ? <span role="status">正在读取这一层…</span> :
      pair.map(({op},i)=>{
        const labels=i===0 ? ['层输入','注意力更新','中间值'] : ['中间值','前馈更新','层输出'];
        const modified=!!op.attributes.surgery_modified;
        return <div key={op.op_id} className={styles.sum} data-residual={op.op_type}>
          {labels.map((label,j)=>{
            const value=content.rows![i*3+j][dim];
            if (i===1 && j===0 && pair[0].ids[2]===pair[1].ids[0]) return null;
            return <div className={styles.term} data-result={j===2 || undefined} key={label}>
              <span>{j===1?'＋':j===2 && !modified?'＝':''}</span>
              {j===2 && onOpen ? <button className={styles.link} title={'打开'+label+'的完整向量'}
                onClick={()=>onOpen(op,[position,dim])}>{label} ↗</button> : <span>{label}</span>}
              <code title={exactScalar(value)}>{full ? exactScalar(value) : String(Number(value.toPrecision(6)))}</code>
            </div>;
          })}
          {modified && <small>输出经过干预，可能与两项相加的结果不同。</small>}
        </div>;
      })}
    {onOpen && <small>点「中间值」或「层输出」核对完整向量。</small>}
  </section>;
}
