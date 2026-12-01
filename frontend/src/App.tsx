import { useEffect } from 'react';
import { Box,Play } from 'lucide-react';
import { useAppStore } from './store/useAppStore';
import { workbenches } from './workbenches/registry';
export default function App(){
  const state=useAppStore(),{health,activeTrace,bootstrap}=state;
  useEffect(()=>{void bootstrap();},[bootstrap]);
  const Workbench=workbenches.find(item=>item.id===state.activeWorkbench)!.component;
  return <div className="app"><header><div className="brand"><Box/><div>GlassBox <b>AI</b><small>大模型数值实验室</small></div></div><span className="badge">{health?'后端在线 · '+health.version:'后端未连接'}</span>{health&&<span className="badge">{health.cuda_available?`${health.gpu_name} · CUDA`:'CPU 模式'}</span>}<label>模型 <select value={state.activeModelId??''} onChange={event=>state.setModel(event.target.value)}>{!state.models.length&&<option value="">等待模型</option>}{state.models.map(model=><option key={model.model_id} value={model.model_id}>{model.name}</option>)}</select></label></header>
  <form className="command" onSubmit={event=>{event.preventDefault();void state.runForwardTrace();}}><label>提示词 <input value={state.promptText} onChange={event=>useAppStore.setState({promptText:event.target.value})}/></label><label><input type="checkbox" checked={state.addBos} onChange={event=>useAppStore.setState({addBos:event.target.checked})}/> 起始词元</label><button className="primary" disabled={state.loadingTrace||!state.activeModelId}><Play size={14}/>{state.loadingTrace?'追踪中…':'运行前向追踪'}</button>{['我爱数学','春风吹又生','Hello AI!'].map(text=><button type="button" key={text} onClick={()=>useAppStore.setState({promptText:text})}>{text}</button>)}{activeTrace&&<span className="badge" title={activeTrace.text}>{activeTrace.timing_ms.toFixed(1)} 毫秒 · {activeTrace.total_ops} 个微算子</span>}</form>
  {state.error&&<div role="alert">{state.error} <button onClick={()=>void (state.activeModelId?state.runForwardTrace():bootstrap())}>重试</button></div>}
  <div className="shell"><nav aria-label="工作台"><small>工作台</small>{workbenches.map(({id,order,icon:Icon,name})=><button key={id} aria-current={state.activeWorkbench===id?'page':undefined} onClick={()=>state.jumpToWorkbench(id)}><Icon size={18}/><span>{name}</span><small>0{order}</small></button>)}</nav><Workbench/></div></div>;
}
