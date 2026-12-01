import { create } from 'zustand';
import { api } from '../api/client';
import type { HealthInfo, LoadRequest, ModelPreset, ModelSummary, Sampling, TraceSummary } from '../types/api';
export type WorkbenchId='macro3d'|'stepper'|'tensor'|'params'|'backprop'|'interp'|'models';
interface State {
  health:HealthInfo|null; presets:ModelPreset[]; models:ModelSummary[]; activeModelId:string|null; promptText:string; addBos:boolean; sampling:Sampling;
  activeTrace:TraceSummary|null; loadingTrace:boolean; error:string|null; activeWorkbench:WorkbenchId;
  selectedOpId:string|null; selectedTensorId:string|null; selectedCoord:number[]|null; selectedParamName:string|null; pinnedDims:number[];
  bootstrap:()=>Promise<void>; loadModel:(request:LoadRequest)=>Promise<void>; setModel:(id:string)=>void; runForwardTrace:(text?:string)=>Promise<void>;
  openTrace:(traceId:string)=>Promise<void>; selectParam:(paramName:string)=>void;
  selectOp:(id:string)=>void; inspectTensor:(id:string,coord?:number[],paramName?:string|null)=>void; jumpToWorkbench:(id:WorkbenchId)=>void; togglePin:(dim:number)=>void;
}
const emptySelection={selectedOpId:null,selectedTensorId:null,selectedCoord:null,selectedParamName:null};
let boot:Promise<void>|null=null, generation=0;
export const useAppStore=create<State>((set,get)=>({
  health:null,presets:[],models:[],activeModelId:null,promptText:'我爱数学',addBos:false,sampling:{temperature:0.85,top_k:50,top_p:0.85,repetition_penalty:1,do_sample:true,seed:42},
  activeTrace:null,loadingTrace:false,error:null,activeWorkbench:'tensor',...emptySelection,pinnedDims:[],
  bootstrap:()=>boot??=(async()=>{
    try { set({error:null}); const [health,presets,models]=await Promise.all([api.health(),api.presets(),api.models()]); set({health,presets,models});
      if(models.length) get().setModel(models[0].model_id); else await get().loadModel({preset:'minimind-micro'});
      if(get().activeModelId) await get().runForwardTrace();
    } catch(error){set({error:String(error)});} finally {boot=null;}
  })(),
  loadModel:async request=>{try {const model=await api.loadModel(request);set(state=>({models:[...state.models.filter(item=>item.model_id!==model.model_id),model]}));get().setModel(model.model_id);}catch(error){set({error:String(error)});}},
  setModel:id=>{generation++;set({activeModelId:id,activeTrace:null,loadingTrace:false,error:null,...emptySelection});},
  runForwardTrace:async(text=get().promptText)=>{const {activeModelId,addBos,sampling}=get(); if(!activeModelId)return;
    const ticket=++generation;set({loadingTrace:true,error:null,promptText:text});
    try {const trace=await api.forward({model_id:activeModelId,text,add_bos:addBos,sampling}); if(ticket===generation){const first=trace.ops[0]; set({activeTrace:trace,...emptySelection,selectedOpId:first?.op_id??null,selectedTensorId:first?.outputs[0]?.tensor_id??null});}}
    catch(error){if(ticket===generation)set({error:String(error)});}finally{if(ticket===generation)set({loadingTrace:false});}
  },
  selectOp:id=>{const op=get().activeTrace?.ops.find(item=>item.op_id===id);if(op)set({...emptySelection,selectedOpId:id,selectedTensorId:op.outputs[0]?.tensor_id??null});},
  openTrace:async traceId=>{const ticket=++generation;set({loadingTrace:true,error:null});try{const trace=await api.trace(traceId);if(ticket===generation){const first=trace.ops[0];set({activeTrace:trace,activeModelId:trace.model_id,promptText:trace.text,...emptySelection,selectedOpId:first?.op_id??null,selectedTensorId:first?.outputs[0]?.tensor_id??null});}}catch(error){if(ticket===generation)set({error:String(error)});}finally{if(ticket===generation)set({loadingTrace:false});}},
  selectParam:paramName=>set({selectedParamName:paramName,activeWorkbench:'params'}),
  inspectTensor:(id,coord,paramName)=>set(state=>({selectedTensorId:id,selectedCoord:coord??null,selectedParamName:paramName===undefined&&id===state.selectedTensorId?state.selectedParamName:paramName??null,selectedOpId:id===state.selectedTensorId?state.selectedOpId:state.activeTrace?.ops.find(op=>op.outputs.some(slot=>slot.tensor_id===id))?.op_id??null})),
  jumpToWorkbench:activeWorkbench=>set({activeWorkbench}),togglePin:dim=>set(state=>({pinnedDims:state.pinnedDims.includes(dim)?state.pinnedDims.filter(value=>value!==dim):[dim,...state.pinnedDims]})),
}));
