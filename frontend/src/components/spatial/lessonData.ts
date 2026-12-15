import { api, fetchTensorSlice } from '../../api/client';
import type { JsonNumber, OpRecord, ProvenanceResult, TensorRef, TraceSummary } from '../../types/api';
import { exactScalar } from '../common/ScalarFormat';
import type { Chapter, Column, Flow, Ink, Point, Scalar, VectorTerm } from './spatialTypes';

export const intRange=(n:number)=>Array.from({length:n},(_,i)=>i);
export function windowAround(size:number, selected:number, count=6) {
  const start = Math.min(Math.max(0,size-count),Math.max(0,selected-Math.floor(count/2)));
  return intRange(Math.min(size,count)).map(i=>i+start);
}
export const projectionAxes=(width:number,d:number)=>intRange(Math.min(3,width)).map(i=>(d+i)%width);

export function numberOf(value:JsonNumber | null | undefined) {
  if(typeof value==='number') return value;
  if(value?.special==='-inf') return -Infinity;
  if(value?.special==='+inf') return Infinity;
  if(value?.special==='nan') return NaN;
  if(value?.value!=null) return value.value;
  throw new Error('记录中缺少该数值。');
}
export function short(value:Scalar,digits=5) {
  if(typeof value==='string')return value;
  if(!Number.isFinite(value))return exactScalar(value);
  if(value===0)return '0';
  const abs=Math.abs(value);
  if(abs<1e-4||abs>1e4) return value.toExponential(Math.min(2,digits-1)).replace('e+','e');
  return String(Number(value.toPrecision(digits)));
}
export function tokenName(trace:TraceSummary,i:number) {return (i+1)+' · '+trace.tokens[i].display;}
export function point(values:number[]):Point {
  if(!values.length || values.some(v=>!Number.isFinite(v)))throw new Error('含有非有限数值，不能画成方向向量。请到二维读数检查。');
  return [values[0], values[1] ?? 0, values[2] ?? 0];
}
export function term(name:string,symbol:string,ink:Ink,values:number[]):VectorTerm {
  return {name,symbol,ink,value:point(values)};
}
export const chapter=(title:string,insight:string,formula:string):Chapter=>({title,insight,formula});
export const column=(name:string,symbol:string,ink:Ink,values:Scalar[],probability=false):Column=>({name,symbol,ink,values,probability});
export function flow(indices:number[],active:number,columns:Column[],operators:string[],extra:Partial<Flow>={}):Flow {
  if(!indices.length || columns.some(c=>c.values.length!==indices.length || c.values.some(v=>v==null)))throw new Error('运算两侧的分量未对齐。');
  return {kind:'flow',columns,operators,indices,active,labels:indices.map(String),...extra};
}
export function peer(trace:TraceSummary,op:OpRecord,type:string) {
  const ref=trace.ops.find(o=>o.layer_idx===op.layer_idx && o.block===op.block && o.op_type===type &&
    o.attributes.expert_idx===op.attributes.expert_idx);
  if(!ref)throw new Error('这条记录缺少相应的运算。');
  return ref;
}

export function input(trace:TraceSummary,op:OpRecord,slot:string) {
  const binding=op.inputs.find(b=>b.slot===slot);
  const ref=binding && trace.tensors[binding.tensor_id];
  if(!ref)throw new Error('找不到这一步使用的输入。');
  return ref;
}

export async function row(ref:TensorRef,fixed:number[],signal:AbortSignal) {
  signal.throwIfAborted();
  const width=ref.shape.at(-1);
  if(!width || fixed.length!==ref.shape.length-1 || fixed.some((n,i)=>!Number.isInteger(n)||n<0||n>=ref.shape[i]))
    throw new Error('选择的位置和记录的张量形状不一致。');
  const slice=await fetchTensorSlice(ref.tensor_id,{fixed_axes:fixed});
  signal.throwIfAborted();
  if(slice.data.length!==width || slice.tensorId!==ref.tensor_id)throw new Error('读取的分量与所选行不一致。');
  return slice.data;
}

export async function provenance<K extends ProvenanceResult['kind']>(
  trace:TraceSummary,op:OpRecord,coord:number[],kind:K,signal:AbortSignal
):Promise<Extract<ProvenanceResult,{kind:K}>> {
  signal.throwIfAborted();
  if(!op.supports_provenance || !op.outputs[0])throw new Error('这条记录不支持逐项核对。');
  const slot=op.outputs[0].slot;
  const result=await api.provenance(trace.trace_id,op.op_id,{output_slot:slot,output_coord:coord});
  signal.throwIfAborted();
  if(result.kind!==kind || result.output_slot!==slot || result.output_coord.join()!==coord.join())
    throw new Error('返回的数值与当前位置不一致。');
  return result as Extract<ProvenanceResult,{kind:K}>;
}
export const noteForWindow=(indices:number[],n:number,unit='项')=>indices.length<n
  ? '展示第 '+(indices[0]+1)+'–'+(indices.at(-1)!+1)+' '+unit+'，共 '+n+' '+unit+'。' : '';
