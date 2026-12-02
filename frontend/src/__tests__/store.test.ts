import {afterEach,beforeEach,expect,it,vi} from 'vitest';
import {api} from '../api/client';
import {useAppStore as store} from '../store/useAppStore';
import type {HealthInfo,ModelSummary,TraceSummary} from '../types/api';
const model:ModelSummary={model_id:'mdl',name:'测试',device:'cpu',config:{},active_params:32,total_params:32,param_count_breakdown:{}};
it('等待另一项目录刷新时也能使用当前请求已经读到的训练模型',async()=>{
  let first!: (rows:ModelSummary[])=>void, second!: (rows:ModelSummary[])=>void;
  vi.spyOn(api,'models').mockImplementationOnce(()=>new Promise(resolve=>{first=resolve;}))
    .mockImplementationOnce(()=>new Promise(resolve=>{second=resolve;}));
  vi.spyOn(api,'forward').mockResolvedValue(trace);
  const navigating=store.getState().openModelInference('mdl','春');
  const refreshing=store.getState().refreshModels();
  first([model]);await navigating;
  expect(store.getState()).toMatchObject({activeTrace:trace,models:[model],error:null});
  second([model]);await refreshing;
});
it('连续训练的新模型可直接进入推理，旧在途请求不会切回已离开的模型',async()=>{
  let deliver!: (models:ModelSummary[])=>void;
  vi.spyOn(api,'models').mockImplementationOnce(()=>new Promise(resolve=>{deliver=resolve;})).mockResolvedValue([model]);
  const forward=vi.spyOn(api,'forward').mockResolvedValue(trace);
  const obsolete=store.getState().openModelInference('old','春');
  store.getState().setModel('other');
  deliver([]); await obsolete;
  expect(forward).not.toHaveBeenCalled();
  await store.getState().openModelInference('mdl','春');
  expect(forward).toHaveBeenCalledWith(expect.objectContaining({model_id:'mdl',text:'春'}));
  expect(store.getState()).toMatchObject({activeWorkbench:'stepper',activeModelId:'mdl',activeTrace:trace,models:[model]});
});
it('从高级图打开首个算子时定位到读数，从主导航打开时回到总图',()=>{
  store.setState({activeTrace:{...trace,ops:[{op_id:'op_000',outputs:[{tensor_id:'embedding'}]} as TraceSummary['ops'][number]]}});
  store.getState().jumpToWorkbench('stepper','op_000');
  expect(store.getState()).toMatchObject({stepperEntryOpId:'op_000',selectedTensorId:'embedding'});
  store.getState().jumpToWorkbench('stepper');
  expect(store.getState().stepperEntryOpId).toBeNull();
});
const trace:TraceSummary={model_id:'mdl',trace_id:'tr',text:'我爱数学',tensors:{},ops:[],tokens:[],total_ops:0,next_token:{id:1,token:'A',display:'A',utf8_bytes:[65],byte_length:1,prob:1,sampled_token_id:1,sampled_token_text:'A',sampled_prob:1,top_candidates:[]},timing_ms:2};
beforeEach(()=>store.setState(store.getInitialState(),true));afterEach(()=>vi.restoreAllMocks());
it('首次启动去重，自动加载微型模型并用默认提示追踪',async()=>{vi.spyOn(api,'health').mockResolvedValue({status:'ok'} as HealthInfo);vi.spyOn(api,'presets').mockResolvedValue([]);vi.spyOn(api,'models').mockResolvedValue([]);const load=vi.spyOn(api,'loadModel').mockResolvedValue(model),forward=vi.spyOn(api,'forward').mockResolvedValue(trace);await Promise.all([store.getState().bootstrap(),store.getState().bootstrap()]);expect(load).toHaveBeenCalledTimes(1);expect(load).toHaveBeenCalledWith({preset:'minimind-micro'});expect(forward).toHaveBeenCalledWith(expect.objectContaining({model_id:'mdl',text:'我爱数学',add_bos:false}));expect(store.getState()).toMatchObject({activeWorkbench:'stepper',activeTrace:trace,error:null,loadingTrace:false});});
it('切换模型时清除过期选中态，忽略旧模型在途追踪',async()=>{store.getState().setModel('mdl');let resolve!:(value:TraceSummary)=>void;vi.spyOn(api,'forward').mockImplementation(()=>new Promise(done=>{resolve=done;}));const run=store.getState().runForwardTrace();expect(store.getState().loadingTrace).toBe(true);store.getState().inspectTensor('first',[1,2]);store.getState().setModel('next');resolve(trace);await run;expect(store.getState()).toMatchObject({activeModelId:'next',activeTrace:null,selectedCoord:null,loadingTrace:false});});
it('联动算子、参数、坐标、固定维度与工作台',()=>{store.setState({activeTrace:{...trace,ops:[{op_id:'op',outputs:[{slot:'out',tensor_id:'out'}]} as TraceSummary['ops'][number]]}});const actions=store.getState();actions.selectOp('op');expect(store.getState().selectedTensorId).toBe('out');actions.inspectTensor('weight',[0,1],'参数');actions.inspectTensor('weight',[1,3]);actions.togglePin(3);actions.jumpToWorkbench('params');expect(store.getState()).toMatchObject({selectedParamName:'参数',selectedCoord:[1,3],selectedOpId:null,pinnedDims:[3],activeWorkbench:'params'});actions.togglePin(3);expect(store.getState().pinnedDims).toEqual([]);});
it('追踪错误可见并结束加载态',async()=>{store.getState().setModel('mdl');vi.spyOn(api,'forward').mockRejectedValue(new Error('输入无效'));await store.getState().runForwardTrace();expect(store.getState().error).toContain('输入无效');expect(store.getState().loadingTrace).toBe(false);});
