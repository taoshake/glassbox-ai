import { create } from 'zustand';
import { api } from '../api/client';
import type { HealthInfo, LoadRequest, ModelPreset, ModelSummary, Sampling, TraceSummary } from '../types/api';
export type WorkbenchId='macro3d'|'stepper'|'tensor'|'params'|'backprop'|'interp'|'models';
interface State {
  health:HealthInfo|null; presets:ModelPreset[]; models:ModelSummary[]; activeModelId:string|null; promptText:string; addBos:boolean; sampling:Sampling;
  recordedBos?:boolean;
  activeTrace:TraceSummary|null; loadingTrace:boolean; error:string|null; activeWorkbench:WorkbenchId;
  stepperEntryOpId:string|null; selectedOpId:string|null; selectedTensorId:string|null; selectedCoord:number[]|null; selectedParamName:string|null; pinnedDims:number[];
  bootstrap:()=>Promise<void>; loadModel:(request:LoadRequest,onError?:(message:string)=>void)=>Promise<void>; setModel:(id:string)=>void; runForwardTrace:(text?:string)=>Promise<void>;
  openTrace:(traceId:string)=>Promise<void>; selectParam:(paramName:string)=>void;
  refreshModels:()=>Promise<ModelSummary[]>; openModelInference:(modelId:string,text?:string)=>Promise<void>;
  lessonTarget?:{tensorId:string;index:number;token:string};
  openLessonTrace:(trace:TraceSummary,opId?:string,coord?:number[],token?:string)=>Promise<boolean>;
  selectOp:(id:string)=>void; inspectTensor:(id:string,coord?:number[],paramName?:string|null)=>void; jumpToWorkbench:(id:WorkbenchId,opId?:string)=>void; togglePin:(dim:number)=>void;
}
const emptySelection={selectedOpId:null,selectedTensorId:null,selectedCoord:null,selectedParamName:null};
let boot:Promise<void>|null=null, generation=0;
let directoryRequest=0;
export const useAppStore=create<State>((set,get)=>({
  health:null,presets:[],models:[],activeModelId:null,promptText:'我爱数学',addBos:false,sampling:{temperature:0.85,top_k:50,top_p:0.85,repetition_penalty:1,do_sample:true,seed:42},
  activeTrace:null,loadingTrace:false,error:null,activeWorkbench:'stepper',stepperEntryOpId:null,...emptySelection,pinnedDims:[],
  bootstrap:()=>boot??=(async()=>{
    try { set({error:null}); const [health,presets,models]=await Promise.all([api.health(),api.presets(),api.models()]); set({health,presets,models});
      if(models.length) get().setModel(models[0].model_id); else await get().loadModel({preset:'minimind-micro'});
      if(get().activeModelId) await get().runForwardTrace();
    } catch(error){set({error:String(error)});} finally {boot=null;}
  })(),
  loadModel:async (request,onError)=>{
    try {
      const model=await api.loadModel(request);
      set(state=>({models:[...state.models.filter(item=>item.model_id!==model.model_id),model]}));
      get().setModel(model.model_id);
    } catch (error) {
      const message=error instanceof Error ? error.message : String(error);
      if (onError) onError(message);
      else set({error:message});
    }
  },
  setModel:id=>{generation++;set({activeModelId:id,stepperEntryOpId:null,activeTrace:null,loadingTrace:false,error:null,...emptySelection});},
  refreshModels:async()=>{
    const ticket=++directoryRequest;
    const models=await api.models();
    if(ticket===directoryRequest)set({models});
    return models;
  },
  openLessonTrace:async(record,opId,coord,token)=>{
    const ticket = ++generation;
    const models = await get().refreshModels();
    if (ticket !== generation) return false;
    const model = models.find(item=>item.model_id===record.model_id);
    if (!model || model.training_steps !== record.training_steps) {
      throw new Error('这台练习模型已被移除或再次训练。可以回看本课，或从右上角进入自己的工作台。');
    }
    // The server keeps only a bounded number of tapes. On eviction, repeat
    // the same greedy observation instead of using the free-play sampler.
    let trace: TraceSummary;
    try {
      trace = await api.trace(record.trace_id);
    } catch {
      trace = await api.forward({model_id:model.model_id,text:record.text,add_bos:false,
        sampling:{do_sample:false,temperature:1,repetition_penalty:1}});
    }
    if (ticket !== generation) return false;
    const original = record.ops.find(item=>item.op_id===opId);
    const op = original ? trace.ops.find(item=>item.op_type===original.op_type && item.layer_idx===original.layer_idx) : trace.ops[0];
    if (!op || (opId && !original) || trace.model_id!==model.model_id || trace.training_steps!==record.training_steps ||
        trace.text!==record.text || trace.next_token.sampled_token_id!==record.next_token.sampled_token_id) {
      throw new Error('这次记录与课堂示例不一致，请重新打开入门课。');
    }
    const tensorId=op.outputs[0]?.tensor_id;
    set({activeWorkbench:'stepper',activeModelId:model.model_id,activeTrace:trace,promptText:trace.text,addBos:false,recordedBos:false,
      lessonTarget:token && tensorId && coord?.length===1 ? {tensorId,index:coord[0],token} : undefined,
      error:null,loadingTrace:false,...emptySelection,selectedOpId:op.op_id,selectedCoord:coord??null,
      stepperEntryOpId:opId ? op.op_id : null,selectedTensorId:tensorId??null});
    return true;
  },
  openModelInference:async(modelId,text=get().promptText)=>{
    const ticket=++generation;
    set({activeWorkbench:'stepper',activeModelId:modelId,activeTrace:null,stepperEntryOpId:null,
      promptText:text,loadingTrace:true,error:null,...emptySelection});
    try {
      const available=await get().refreshModels();
      if(ticket!==generation)return;
      const trained=available.find(model=>model.model_id===modelId);
      if(!trained)throw new Error('这次训练的模型已从后端移除。');
      if(!get().models.some(model=>model.model_id===modelId))set(state=>({models:[...state.models,trained]}));
      await get().runForwardTrace(text);
    } catch(reason) {
      if(ticket===generation)set({loadingTrace:false,error:String(reason)});
    }
  },
  runForwardTrace:async(text=get().promptText)=>{const {activeModelId,addBos,sampling}=get(); if(!activeModelId)return;
    const ticket=++generation;set({loadingTrace:true,error:null,promptText:text});
    try {const trace=await api.forward({model_id:activeModelId,text,add_bos:addBos,sampling}); if(ticket===generation){const first=trace.ops[0]; set({activeTrace:trace,recordedBos:addBos,stepperEntryOpId:null,...emptySelection,selectedOpId:first?.op_id??null,selectedTensorId:first?.outputs[0]?.tensor_id??null});}}
    catch(error){if(ticket===generation)set({error:String(error)});}finally{if(ticket===generation)set({loadingTrace:false});}
  },
  selectOp:id=>{const op=get().activeTrace?.ops.find(item=>item.op_id===id);if(op)set({...emptySelection,selectedOpId:id,selectedTensorId:op.outputs[0]?.tensor_id??null});},
  openTrace:async traceId=>{const ticket=++generation;set({loadingTrace:true,error:null});try{const trace=await api.trace(traceId);if(ticket===generation){const first=trace.ops[0];set({activeTrace:trace,recordedBos:undefined,stepperEntryOpId:null,activeModelId:trace.model_id,promptText:trace.text,...emptySelection,selectedOpId:first?.op_id??null,selectedTensorId:first?.outputs[0]?.tensor_id??null});}}catch(error){if(ticket===generation)set({error:String(error)});}finally{if(ticket===generation)set({loadingTrace:false});}},
  selectParam:paramName=>set({selectedParamName:paramName,activeWorkbench:'params'}),
  inspectTensor:(id,coord,paramName)=>set(state=>({selectedTensorId:id,selectedCoord:coord??null,selectedParamName:paramName===undefined&&id===state.selectedTensorId?state.selectedParamName:paramName??null,selectedOpId:id===state.selectedTensorId?state.selectedOpId:state.activeTrace?.ops.find(op=>op.outputs.some(slot=>slot.tensor_id===id))?.op_id??null})),
  jumpToWorkbench:(activeWorkbench,opId)=>{
    const op=activeWorkbench==='stepper' && opId ? get().activeTrace?.ops.find(item=>item.op_id===opId) : undefined;
    set({activeWorkbench,stepperEntryOpId:op?.op_id??null,
      ...(op && {...emptySelection,selectedOpId:op.op_id,selectedTensorId:op.outputs[0]?.tensor_id??null})});
  },
  togglePin:dim=>set(state=>({pinnedDims:state.pinnedDims.includes(dim)?state.pinnedDims.filter(value=>value!==dim):[dim,...state.pinnedDims]})),
}));
