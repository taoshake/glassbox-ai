import { useEffect,useMemo,useState } from 'react';
import { api,fetchPlane } from '../api/client';
import { useAppStore } from '../store/useAppStore';
import type { ParameterInfo,TensorRef,TraceSummary,OpRecord } from '../types/api';
import { MatrixHeatmapGL } from '../components/webgl/MatrixHeatmapGL';
import { VirtualTensorGrid } from '../components/inspector/VirtualTensorGrid';
import { TensorStatsPanel } from '../components/inspector/TensorStatsPanel';
import { formatScalar } from '../components/common/ScalarFormat';
import { KatexFormula } from '../components/common/KatexFormula';
import { SourceCodeViewer } from '../components/common/SourceCodeViewer';

function useResource<Result>(key:string|null,load:(signal:AbortSignal)=>Promise<Result>){
  const [result,setResult]=useState<{key:string;value?:Result;error?:string}>();
  useEffect(()=>{if(key===null)return;const controller=new AbortController();load(controller.signal).then(value=>{if(!controller.signal.aborted)setResult({key,value});}).catch(error=>{if(!controller.signal.aborted)setResult({key,error:String(error)});});return()=>controller.abort();},[key]);
  return result?.key===key?result:undefined;
}
const blocks:Record<string,string>={embedding:'词嵌入 (Embedding)',input_layernorm:'输入归一化 (InputLN)',self_attn:'自注意力 (Attention)',residual_1:'注意力残差 (Residual)',post_attention_layernorm:'后归一化 (PostLN)',mlp:'前馈网络 (MLP)',mlp_moe:'专家网络 (MoE)',residual_2:'前馈残差 (Residual)',final_norm:'最终归一化 (FinalLN)',lm_head:'语言模型头 (LM Head)',sampling:'采样 (Sampling)'};
type Entry={id:string;name:string;shape:number[];section:string;group:string;param?:string;op?:string};
function traceEntries(trace:TraceSummary|null):Entry[]{
  if(!trace)return [];const owners=new Map<string,OpRecord>();for(const op of trace.ops){for(const slot of [...op.outputs,...op.inputs,...op.params])if(!owners.has(slot.tensor_id))owners.set(slot.tensor_id,op);if(op.delta.delta_tensor_id)owners.set(op.delta.delta_tensor_id,op);}
  return Object.values(trace.tensors).map(ref=>{const op=owners.get(ref.tensor_id),block=blocks[op?.block??'']??'其他张量';return {id:ref.tensor_id,name:ref.name,shape:ref.shape,section:op?.layer_idx!=null?`第 ${op.layer_idx} 层 (Layer ${op.layer_idx})`:block,group:op?.layer_idx!=null?block:'',op:op?.op_id};});
}
function paramEntry(param:ParameterInfo):Entry{return {id:param.tensor_id,name:param.param_name,param:param.param_name,shape:param.shape,section:param.layer_idx===null?'全局参数':`第 ${param.layer_idx} 层`,group:param.module_group};}
function groupBy(items:Entry[],field:'section'|'group'){const groups=new Map<string,Entry[]>();for(const entry of items){const key=entry[field];if(!groups.has(key))groups.set(key,[]);groups.get(key)!.push(entry);}return [...groups];}
function Inspector({meta,trace,op}:{meta:TensorRef;trace:TraceSummary|null;op?:OpRecord}){
  const coord=useAppStore(state=>state.selectedCoord),inspect=useAppStore(state=>state.inspectTensor);
  const [layout,setLayout]=useState('分屏'),[stride,setStride]=useState(1),[source,setSource]=useState(false);
  const fixed=meta.shape.slice(0,-2).map((_,idx)=>coord?.[idx]??0),id=meta.tensor_id,rank=meta.shape.length,vector=rank===1;
  const step=coord?.slice(-2).some((value,idx,tail)=>(!vector||idx===tail.length-1)&&value%stride!==0)?1:stride;
  const rows=vector?1:Math.ceil(meta.shape.at(-2)!/step),cols=Math.ceil(meta.shape.at(-1)!/step);
  const key=JSON.stringify([id,fixed,step]),plane=useResource(key,signal=>fetchPlane(id,meta.shape,fixed,step,signal));
  const selected:[number,number]|null=coord?[vector?0:coord.at(-2)!/step,coord.at(-1)!/step]:null;
  const choose=(row:number,col:number)=>inspect(id,vector?[col*step]:[...fixed,row*step,col*step]);
  const labels=useMemo(()=>{function axisLabels(axis:string|undefined,count:number){if(!axis)return undefined;const tokens=trace?.tokens;return Array.from({length:count},(_,idx)=>{const index=idx*step;return `${axis} ${index}${tokens&&['token','query_token','key_token'].includes(axis)&&tokens[index]?' · '+tokens[index].display:''}`;});}return {rowLabels:vector?undefined:axisLabels(meta.axis_names.at(-2),rows),colLabels:axisLabels(meta.axis_names.at(-1),cols)};},[meta,trace,rows,cols,vector,step]);
  const data=plane?.value,props=data?{data,rows,cols,selected,onCellClick:choose,...labels}:null;
  return <><div className="inspect-center"><section className="panel"><small>当前张量 / {meta.dtype}</small><h2>{meta.name}</h2><code>{id}</code><p>{meta.axis_names.join(' × ')}　[{meta.shape.join(' × ')}]</p><div className="tools">{fixed.map((value,idx)=><label key={idx}>{meta.axis_names[idx]} <input type="number" min={0} max={meta.shape[idx]-1} value={value} onChange={event=>{const next=coord?[...coord]:meta.shape.map(()=>0);next[idx]=Math.min(meta.shape[idx]-1,Math.max(0,Math.trunc(+event.target.value)));inspect(id,next);}}/></label>)}<select aria-label="切片精度" value={step} onChange={event=>{inspect(id,[...fixed,...(vector?[0]:[0,0])]);setStride(+event.target.value);}}>{[1,2,4,8,16].map(value=><option value={value} key={value}>{value===1?'完整切片':`步长 ${value} 预览`}</option>)}</select>{['分屏','热力图','数值表'].map(name=><button key={name} aria-pressed={layout===name} onClick={()=>setLayout(name)}>{name}</button>)}</div></section>
    {props?<>{layout!=='数值表'&&<MatrixHeatmapGL {...props}/>} {layout!=='热力图'&&<VirtualTensorGrid {...props} step={step}/>}</>:<p role="status">{plane?.error??'正在读取浮点切片…'}</p>}
    {op&&<section className="panel"><h3>{op.display_name}</h3><p>{op.zh_explain}</p><KatexFormula latex={op.formula_latex}/><button onClick={()=>setSource(!source)}>{source?'收起':'查看'}参考源码</button>{source&&<SourceCodeViewer {...op.source_ref}/>}</section>}</div>
    <aside className="inspect-right"><section className="panel"><h3>单元格检查 <small>Cell</small></h3>{selected&&data?<><code>[{coord!.join(', ')}]</code><strong className="reading">{String(data[selected[0]*cols+selected[1]])}</strong>{['行','列'].map((label,axis)=>{const index=selected[axis===0?1:0],count=axis===0?cols:rows,start=Math.max(0,index-3),end=Math.min(count,index+4);return <p key={label}>{label}向量 [{start*step}…{(end-1)*step}]<br/><code>{Array.from({length:end-start},(_,idx)=>formatScalar(data[axis===0?selected[0]*cols+start+idx:(start+idx)*cols+selected[1]],5)).join(' · ')}</code></p>;})}</>:<p>点击热力图或数值表中的格子查看原始值。</p>}</section><TensorStatsPanel tensor={meta} onSelect={point=>{setStride(1);inspect(id,point);}}/></aside></>;
}
export default function TensorWorkbench(){
  const {activeTrace:trace,activeModelId,selectedTensorId:id,selectedOpId,inspectTensor}=useAppStore();
  const [tab,setTab]=useState('追踪'),[search,setSearch]=useState(''),[target,setTarget]=useState(''),[diff,setDiff]=useState<{base:string;other:string;id:string}|null>(null),[error,setError]=useState('');
  const params=useResource(activeModelId,()=>api.parameters(activeModelId!)),traced=useMemo(()=>traceEntries(trace),[trace]),parameters=useMemo(()=>params?.value?.map(paramEntry)??[],[params]);
  const entries=tab==='追踪'?traced:parameters,groups=useMemo(()=>groupBy(entries.filter(item=>(item.name+' '+item.id+' '+item.section+' '+item.group).toLowerCase().includes(search.toLowerCase())),'section'),[entries,search]);
  const meta=useResource(id,()=>{const ref=trace?.tensors[id!];return ref?.stats?Promise.resolve(ref):api.meta(id!);});
  const options=useMemo(()=>[...new Map([...traced,...parameters].map(entry=>[entry.id,entry])).values()].filter(entry=>entry.id!==id&&entry.shape.join()===meta?.value?.shape.join()),[traced,parameters,id,meta]);
  const other=options.some(entry=>entry.id===target)?target:options[0]?.id;
  const compare=async()=>{if(!id||!other)return;setError('');try{const result=await api.diff(id,other);if(useAppStore.getState().selectedTensorId!==id)return;if(!result.comparable||!result.delta_tensor_id)throw new Error('这两个张量无法比较');setDiff({base:id,other,id:result.delta_tensor_id});inspectTensor(result.delta_tensor_id);}catch(reason){if(useAppStore.getState().selectedTensorId===id)setError(String(reason));}};
  return <div className="workbench"><aside className="tree panel"><small>资源浏览器 / EXPLORER</small><h3>张量目录</h3><div className="tools">{['追踪','参数'].map(name=><button key={name} aria-pressed={tab===name} onClick={()=>setTab(name)}>{name}</button>)}</div><input aria-label="搜索张量" placeholder="搜索张量、层或算子…" value={search} onChange={event=>setSearch(event.target.value)}/>{tab==='参数'&&params?.error&&<p>{params.error}</p>}{groups.map(([section,items])=><details key={`${tab}${section}${!!search}`} open={!!search||items.some(item=>item.id===id)||undefined}><summary>{section} · {items.length}</summary>{groupBy(items,'group').map(([group,list])=><div key={group}>{group&&<h4>{group}</h4>}{list.map(item=><button className={'tree-item '+(id===item.id?'active':'')} key={item.id} title={item.name} onClick={()=>{inspectTensor(item.id,undefined,item.param);if(item.op)useAppStore.setState({selectedOpId:item.op});setError('');}}>{item.name}<small>{item.shape.join(' × ')}</small></button>)}</div>)}</details>)}{!groups.length&&<p>没有匹配的张量。</p>}</aside>
    <main className="workspace"><div className="workspace-title"><small>工作台 03 / TENSOR MICROSCOPE</small><h1>全维度向量与张量显微镜</h1></div>{id&&<div className="tools diff">{diff?.id===id?<><span>差值 B − A · {diff.other} − {diff.base}</span><button onClick={()=>inspectTensor(diff.base)}>返回原张量</button></>:<><select aria-label="同形状对比张量 B" value={other??''} onChange={event=>setTarget(event.target.value)}>{!options.length&&<option value="">无同形状张量</option>}{options.map(entry=><option key={entry.id} value={entry.id}>{entry.name}</option>)}</select><button disabled={!other} onClick={compare}>对比两个张量 (Diff)</button></>}{error&&<span role="alert">{error}</span>}</div>}
    {meta?.value?<div className="inspector"><Inspector key={id} meta={meta.value} trace={trace} op={trace?.ops.find(op=>op.op_id===selectedOpId)}/></div>:<div className="panel empty">{meta?.error??(id?'正在读取元数据…':'运行前向追踪，或从参数目录选择张量。')}</div>}</main></div>;
}
