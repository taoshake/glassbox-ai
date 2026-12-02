import { afterEach, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import type { BinarySliceResult, OpRecord, TensorRef, TraceSummary } from '../types/api';
import type { ReplayContext, ReplayPlaneSpec } from '../components/micro/replay/replayTypes';
import { loadReplayFrame, readReplayPlane, replayCoord, replayPeers, replayPlaneCoord } from '../components/micro/replay/replayData';
import { buildReplayScene } from '../components/micro/replay/replayScenes';

const ref: TensorRef = {tensor_id:'trace:masked', name:'分数', shape:[2,40,40], axis_names:['head','query_token','key_token'], role:'mask', dtype:'float32', stats:null};
const op: OpRecord = {
  op_index:18, op_id:'op_018', op_type:'attn.causal_mask', display_name:'因果掩码', category:'elementwise', layer_idx:0,
  block:'self_attn', parent_group:'layer_0.self_attn', formula_latex:'', zh_explain:'', source_ref:{file:'model.py',start_line:1,end_line:1},
  inputs:[], params:[], outputs:[{slot:'out',tensor_id:ref.tensor_id}], attributes:{}, supports_provenance:false, duration_ms:0,
  delta:{comparable:false,input_tensor_id:null,output_tensor_id:null,delta_tensor_id:null,l2_diff:null,mean_abs_diff:null,max_abs_diff:null,cosine_similarity:null,norm_ratio:null,top_changed:null},
};
const trace: TraceSummary = {trace_id:'trace', model_id:'model', text:'春', total_ops:1, timing_ms:1,
  ops:[op], tensors:{[ref.tensor_id]:ref}, tokens:[{id:0,token:'春',display:'春',utf8_bytes:[230,152,165],byte_length:3}],
  next_token:{id:1,token:'天',display:'天',utf8_bytes:[229,164,169],byte_length:3,prob:0.5,
    sampled_token_id:1,sampled_token_text:'天',sampled_prob:0.5,top_candidates:[]}};
const ctx: ReplayContext = {trace, op, slot:0, coord:[1,27,38], cursor:{head:1,token:27,'page:key_token':38}};
const spec: ReplayPlaneSpec = {key:'output:out', title:'分数', ref, slot:'out', role:'output', coord:ctx.coord};
function reply(id: string, shape: number[], offsets: number[]): BinarySliceResult {
  return {tensorId:id, tensorShape:ref.shape, sliceShape:shape, offsets, data:new Float32Array(shape.reduce((a,b)=>a*b,1)).fill(-Infinity), minFinite:null, maxFinite:null};
}
afterEach(() => vi.restoreAllMocks());

it('长序列最后一个窗口可拾取到原始头、词元和键坐标，并保留掩码', async () => {
  const slice=vi.spyOn(client,'fetchTensorSlice').mockResolvedValue(reply(ref.tensor_id,[12,8],[24,32]));
  const plane=await readReplayPlane(spec,ctx,new AbortController().signal);
  expect(slice).toHaveBeenCalledWith(ref.tensor_id,{fixed_axes:[1],row_start:24,row_end:36,col_start:32,col_end:40});
  expect(replayCoord(ref,op,'out',ctx.cursor)).toEqual(ctx.coord);
  expect(replayPlaneCoord(plane,3*8+6)).toEqual([1,27,38]);
  expect(plane.values[30]).toBe(-Infinity);
  expect(()=>replayPlaneCoord(plane,96)).toThrow('窗口');
});

it('一维采样向量保持词表索引，错误偏移不会产生可拾取的画面', async () => {
  const vocab={...ref, shape:[6400], axis_names:['vocab']};
  const slice=vi.spyOn(client,'fetchTensorSlice').mockResolvedValueOnce(reply(ref.tensor_id,[16],[32]))
    .mockResolvedValueOnce(reply(ref.tensor_id,[16],[48]));
  const request={...spec, ref:vocab, coord:[49]};
  await expect(readReplayPlane(request,ctx,new AbortController().signal)).rejects.toThrow('偏移');
  const plane=await readReplayPlane(request,ctx,new AbortController().signal);
  expect(replayPlaneCoord(plane,1)).toEqual([49]);
  expect(slice).toHaveBeenLastCalledWith(ref.tensor_id,{fixed_axes:[],col_start:48,col_end:64});
});

it('迟到的旧步骤读数和迟到的旧切片均不能提交一帧，失败的切片可重新读取', async () => {
  const old = new AbortController(), later = new AbortController();
  const value={tensor_id:ref.tensor_id,coord:ctx.coord,value:null,special:'-inf' as const};
  let releaseValue!: (v:typeof value)=>void;
  vi.spyOn(client.api,'value').mockImplementationOnce(()=>new Promise(resolve=>{ releaseValue=resolve; })).mockResolvedValue(value);
  let releaseSlice!: (s:BinarySliceResult)=>void;
  const response=reply(ref.tensor_id,[12,8],[24,32]);
  const slice=vi.spyOn(client,'fetchTensorSlice').mockImplementationOnce(()=>new Promise(resolve=>{releaseSlice=resolve;}))
    .mockRejectedValueOnce(new Error('切片暂时不可用')).mockResolvedValue(response);
  const staleRead=loadReplayFrame(ctx,old.signal);
  old.abort(); releaseValue(value);
  await expect(staleRead).rejects.toMatchObject({name:'AbortError'});
  expect(slice).not.toHaveBeenCalled();
  const staleFrame=loadReplayFrame(ctx,later.signal);
  await vi.waitFor(()=>expect(slice).toHaveBeenCalledTimes(1));
  later.abort(); releaseSlice(response);
  await expect(staleFrame).rejects.toMatchObject({name:'AbortError'});
  await expect(loadReplayFrame(ctx,new AbortController().signal)).rejects.toThrow('切片暂时不可用');
  expect((await loadReplayFrame(ctx,new AbortController().signal)).actual.special).toBe('-inf');
});

it('换层时保留前馈归一化块和专家身份，干预步骤保留记录实值', async () => {
  const current={...op, op_type:'rmsnorm.scale', block:'post_attention_layernorm'};
  const right={...current, op_id:'op_065', layer_idx:1};
  expect(replayPeers([current,{...right,block:'input_layernorm'},right],current)).toEqual([current,right]);
  const expert={...op,op_type:'moe.expert.down_proj',attributes:{expert_idx:2}};
  expect(replayPeers([expert,{...expert,layer_idx:1,attributes:{expert_idx:1}}],expert)).toEqual([expert]);
  const modified={...ctx,op:{...op,attributes:{surgery_modified:true}}};
  const plan=await buildReplayScene(modified,undefined,new AbortController().signal);
  expect(plan.family).toBe('generic');
  expect(plan.explanation).toContain('干预');
});
