import { AdvancedHeading } from '../components/common/AdvancedHeading';
import styles from '../components/params/ParamsWorkbench.module.css';
import { SECTION_GUIDES } from '../content/principleGuides';
import tensorMicroscopeArt from '../assets/illustrations/tensor-microscope.jpg';
import { useEffect,useMemo,useRef,useState,type ReactNode } from 'react';
import { GitCompareArrows, ListTree, Microscope } from 'lucide-react';
import { api,fetchPlane } from '../api/client';
import { useAppStore } from '../store/useAppStore';
import type { TensorRef,TraceSummary,OpRecord } from '../types/api';
import { MatrixHeatmapGL } from '../components/webgl/MatrixHeatmapGL';
import { VirtualTensorGrid } from '../components/inspector/VirtualTensorGrid';
import { TensorStatsPanel } from '../components/inspector/TensorStatsPanel';
import { axisLabel } from '../components/micro/vectorSlice';
import { traceEntries, paramEntry, tensorName, type TensorEntry as Entry } from '../components/inspector/tensorCatalog';
import { exactScalar, formatScalar } from '../components/common/ScalarFormat';
import { OperationFormula } from '../components/common/OperationFormula';
import { SourceCodeViewer } from '../components/common/SourceCodeViewer';

function useResource<Result>(key:string|null,load:(signal:AbortSignal)=>Promise<Result>){
  const [result,setResult]=useState<{key:string;value?:Result;error?:string}>();
  useEffect(()=>{if(key===null)return;const controller=new AbortController();load(controller.signal).then(value=>{if(!controller.signal.aborted)setResult({key,value});}).catch(error=>{if(!controller.signal.aborted)setResult({key,error:String(error)});});return()=>controller.abort();},[key]);
  return result?.key===key?result:undefined;
}
function groupBy(items:Entry[],field:'section'|'group'){const groups=new Map<string,Entry[]>();for(const entry of items){const key=entry[field];if(!groups.has(key))groups.set(key,[]);groups.get(key)!.push(entry);}return [...groups];}
function Inspector({meta,trace,op,label,compare}:{meta:TensorRef;trace:TraceSummary|null;op?:OpRecord;label:string;compare:ReactNode}){
  const coord=useAppStore(state=>state.selectedCoord),inspect=useAppStore(state=>state.inspectTensor);
  const [layout,setLayout]=useState('分屏'),[stride,setStride]=useState(1),[source,setSource]=useState(false);
  const fixed=meta.shape.slice(0,-2).map((_,idx)=>coord?.[idx]??0),id=meta.tensor_id,rank=meta.shape.length,vector=rank===1;
  const step=coord?.slice(-2).some((value,idx,tail)=>(!vector||idx===tail.length-1)&&value%stride!==0)?1:stride;
  const rows=vector?1:Math.ceil(meta.shape.at(-2)!/step),cols=Math.ceil(meta.shape.at(-1)!/step);
  const key=JSON.stringify([id,fixed,step]),plane=useResource(key,signal=>fetchPlane(id,meta.shape,fixed,step,signal));
  const selected:[number,number]|null=coord?[vector?0:coord.at(-2)!/step,coord.at(-1)!/step]:null;
  const originalCoord=(row:number,col:number)=>vector?[col*step]:[...fixed,row*step,col*step];
  const choose=(row:number,col:number)=>inspect(id,originalCoord(row,col));
  const labels=useMemo(()=>{function axisLabels(axis:string|undefined,count:number){if(!axis)return undefined;const tokens=trace?.tokens;return Array.from({length:count},(_,idx)=>{const index=idx*step;if(tokens&&['token','query_token','key_token'].includes(axis)&&tokens[index])return tokens[index].display;
    return String(index);});}return {rowLabels:vector?undefined:axisLabels(meta.axis_names.at(-2),rows),colLabels:axisLabels(meta.axis_names.at(-1),cols)};},[meta,trace,rows,cols,vector,step]);
  const data=plane?.value,props=data?{data,rows,cols,selected,originalCoord,onCellClick:choose,...labels}:null;
  return <>
    <div className="inspect-center">
      <div className={styles.tensorInfo}>
        <div>
          <h2 title={[meta.name,id].join('\n')}>{label}</h2>
          <p>{!vector && `行：${axisLabel(meta.axis_names[rank-2])} · `}列：{axisLabel(meta.axis_names[rank-1])} · {meta.shape.join(' × ')} · {meta.dtype}</p>
        </div>
        <div className={styles.tensorControls}>
          {fixed.map((value,idx)=>{
            const axis=meta.axis_names[idx];
            const offset=axis==='head'||axis==='kv_head'?1:0;
            return <label key={idx}>{axisLabel(axis)}
            <input type="number" min={offset} max={meta.shape[idx]-1+offset} value={value+offset} onChange={event=>{
              const next=coord?[...coord]:meta.shape.map(()=>0);
              next[idx]=Math.min(meta.shape[idx]-1,Math.max(0,Math.trunc(+event.target.value)-offset));
              inspect(id,next);
            }}/>
          </label>;})}
          <select aria-label="切片精度" value={step} onChange={event=>{
            inspect(id,[...fixed,...(vector?[0]:[0,0])]);
            setStride(+event.target.value);
          }}>
            {[1,2,4,8,16].map(value=><option value={value} key={value}>
              {value===1?'完整切片':`步长 ${value} 预览`}
            </option>)}
          </select>
          <div className={styles.modeButtons} role="group" aria-label="张量视图">
            {['分屏','热力图','数值表'].map(name=><button key={name} aria-pressed={layout===name}
              onClick={()=>setLayout(name)}>{name}</button>)}
          </div>
        </div>
        {compare}
      </div>
      {props?<>{layout!=='数值表'&&<MatrixHeatmapGL {...props}/>}
        {layout!=='热力图'&&<VirtualTensorGrid {...props} step={step}/>}</>
        :<p role="status">{plane?.error??'正在读取浮点切片…'}</p>}
      {op&&trace&&<section className="panel">
        <h3>{op.display_name}</h3>
        <p>{op.zh_explain}</p><OperationFormula op={op} trace={trace}/>
        <button onClick={()=>setSource(!source)}>{source?'收起':'查看'}参考源码</button>
        {source&&<SourceCodeViewer {...op.source_ref}/>}
      </section>}
    </div>
    <aside className="inspect-right">
      <section className={`panel ${styles.cellInfo}`}>
        <h3>单元格读数</h3>
        <small>原始坐标从 0 开始。{step>1 ? `当前按步长 ${step} 取样。` : ''}</small>
        {selected&&data?<><code>[{coord!.join(', ')}]</code>
          <strong className="reading">{exactScalar(data[selected[0]*cols+selected[1]])}</strong>
          {['行','列'].map((name,axis)=>{
            const index=selected[axis===0?1:0],count=axis===0?cols:rows,start=Math.max(0,index-3),end=Math.min(count,index+4);
            return <p key={name}>{name}向量 [{start*step}…{(end-1)*step}]<br/>
              <code>{Array.from({length:end-start},(_,idx)=>formatScalar(data[axis===0?selected[0]*cols+start+idx:(start+idx)*cols+selected[1]],5)).join(' · ')}</code>
            </p>;
          })}
        </>:<p>点选热力图或数值表中的格子，查看原始值和相邻分量。</p>}
      </section>
      <TensorStatsPanel tensor={meta} onSelect={point=>{setStride(1);inspect(id,point);}}/>
    </aside>
  </>;
}
export default function TensorWorkbench(){
  const {activeTrace:trace,activeModelId,selectedTensorId:id,inspectTensor}=useAppStore();
  const [tab,setTab]=useState('追踪'),[search,setSearch]=useState(''),[target,setTarget]=useState(''),[diff,setDiff]=useState<{base:string;other:string;id:string}|null>(null),[error,setError]=useState('');
  const params=useResource(activeModelId,()=>api.parameters(activeModelId!)),traced=useMemo(()=>traceEntries(trace),[trace]),parameters=useMemo(()=>params?.value?.map(paramEntry)??[],[params]);
  const catalog=useMemo(()=>new Map([...traced,...parameters].map(entry=>[entry.id,entry])),[traced,parameters]);
  const entries=tab==='追踪'?traced:parameters,groups=useMemo(()=>groupBy(entries.filter(item=>(item.name+' '+item.technical+' '+item.section+' '+item.group).toLowerCase().includes(search.toLowerCase())),'section'),[entries,search]);
  const meta=useResource(id,()=>{const ref=trace?.tensors[id!];return ref?.stats?Promise.resolve(ref):api.meta(id!);});
  const options=useMemo(()=>[...catalog.values()].filter(entry=>entry.id!==id&&entry.shape.join()===meta?.value?.shape.join()),[catalog,id,meta]);
  const other=options.some(entry=>entry.id===target)?target:options[0]?.id;
  const compare=async()=>{if(!id||!other)return;setError('');try{const result=await api.diff(id,other);if(useAppStore.getState().selectedTensorId!==id)return;if(!result.comparable||!result.delta_tensor_id)throw new Error('这两个张量无法比较');setDiff({base:id,other,id:result.delta_tensor_id});inspectTensor(result.delta_tensor_id);}catch(reason){if(useAppStore.getState().selectedTensorId===id)setError(String(reason));}};
  const selectedEntry = id ? catalog.get(id) : undefined;
  const [catalogOpen, setCatalogOpen] = useState(false);
  const tree = useRef<HTMLElement>(null);
  useEffect(() => {
    const scroll = tree.current;
    const selected = scroll?.querySelector<HTMLElement>('.tree-item.active');
    if (!scroll || !selected || !scroll.clientHeight || search) return;
    const offset = selected.getBoundingClientRect().top - scroll.getBoundingClientRect().top;
    if (offset < 0 || offset + selected.offsetHeight > scroll.clientHeight) {
      scroll.scrollTop += offset - (scroll.clientHeight - selected.offsetHeight)/2;
    }
  },[id,tab,search,catalogOpen,groups]);
  const comparison = diff && diff.id===id
    ? <div className={styles.compare}><button onClick={()=>inspectTensor(diff.base)}>返回原张量</button></div>
    : <details className={styles.compare}>
      <summary><GitCompareArrows size={15}/>对比同形状张量</summary>
      <p>当前张量是 A。选定 B 后，每个格子显示 B 的值减去 A 的值。正数表示 B 更大。</p>
      <div>
        <select aria-label="同形状对比张量 B" value={other??''} onChange={event=>setTarget(event.target.value)}>
          {!options.length&&<option value="">无同形状张量</option>}
          {options.map(entry=><option key={entry.id} value={entry.id} title={entry.technical}>{entry.fullName}</option>)}
        </select>
        <button disabled={!other} onClick={compare}>查看差值 B − A</button>
        {error&&<span role="alert">{error}</span>}
      </div>
    </details>;
  return <main className={styles.atlas}>
    <AdvancedHeading title="张量显微镜" subtitle="从目录选一个张量。颜色代表数值大小，点击格子可以核对原始读数。"
      illustration={tensorMicroscopeArt} icon={Microscope} guide={SECTION_GUIDES.tool_tensor} />
    <div className={styles.catalog}>
      <button type="button" className={styles.catalogToggle} aria-expanded={catalogOpen}
        onClick={()=>setCatalogOpen(!catalogOpen)}><ListTree size={16}/>{catalogOpen?'收起':'打开'}张量目录</button>
      <aside className={`tree panel ${styles.tree}`} ref={tree} aria-label="张量目录">
        <h3>张量目录</h3>
        <div className={styles.modeButtons} role="group" aria-label="张量来源">
          {['追踪','参数'].map(name=><button key={name} aria-pressed={tab===name} onClick={()=>setTab(name)}>{name}</button>)}
        </div>
        <input aria-label="搜索张量" placeholder="搜索张量、层或算子…" value={search} onChange={event=>setSearch(event.target.value)}/>
        {tab==='参数'&&params?.error&&<p>{params.error}</p>}
        {groups.map(([section,items])=><details key={`${tab}${section}${!!search}`} open={!!search||items.some(item=>item.id===id)||undefined}>
          <summary>{section} <small>{items.length}</small></summary>
          {groupBy(items,'group').map(([group,list])=><div key={group}>
            {group&&<h4>{group}</h4>}
            {list.map(item=><button className={'tree-item '+(id===item.id?'active':'')}
              key={item.id} title={item.technical} onClick={()=>{
                inspectTensor(item.id,undefined,item.param);
                setCatalogOpen(false);
                if(item.op)useAppStore.setState({selectedOpId:item.op});
                setError('');
              }}>{item.name}<small>{item.shape.join(' × ')}</small></button>)}
          </div>)}
        </details>)}
        {!groups.length&&<p>没有匹配的张量。</p>}
      </aside>
      <div className={styles.workspace}>
        {meta?.value?<div className={styles.inspector}>
          <Inspector key={id} label={tensorName(meta.value,catalog)} meta={meta.value} trace={trace}
            compare={comparison} op={trace?.ops.find(op=>op.op_id===selectedEntry?.op)}/>
        </div>:<div className="panel empty">{meta?.error??(id?'正在读取元数据…':'运行前向追踪，或从参数目录选择张量。')}</div>}
      </div>
    </div>
  </main>;
}
