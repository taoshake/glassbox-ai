/// <reference types="vite/client" />
import { afterEach, expect, it, vi } from 'vitest';
import type { MoERouteResult, OpRecord, RoPEResult, TensorRef, TensorStats, TraceSummary } from '../types/api';
import { attentionSequence, buildReplayScene, operandCoordinate, originalRoutedToken, readFullKeyRow,
  replayFamilies, replayFamily, summarizeAttentionRow } from '../components/micro/replay/replayScenes';
import * as client from '../api/client';

const ref = (id: string, shape: number[], axis_names: string[], abs_max = 9): TensorRef => ({
  tensor_id:id, shape, axis_names, name:id, dtype:'float32', role:'activation', stats:{abs_max} as TensorStats,
});
const op = (type: string, ins: string[], out = 'out'): OpRecord => ({
  op_id:type, op_index:0, op_type:type, display_name:type, category:'matmul', layer_idx:0, block:'self_attn',
  parent_group:'layer_0.self_attn', formula_latex:'', zh_explain:'', source_ref:{file:'model.py',start_line:1,end_line:1},
  inputs:ins.map(slot => ({slot,tensor_id:slot})), outputs:[{slot:'out',tensor_id:out}], params:[],
  attributes:{}, supports_provenance:false, duration_ms:0,
  delta:{comparable:false,input_tensor_id:null,output_tensor_id:null,delta_tensor_id:null,l2_diff:null,
    mean_abs_diff:null,max_abs_diff:null,cosine_similarity:null,norm_ratio:null,top_changed:null},
});
const trace = (ops: OpRecord[], tensors: TensorRef[]) => ({
  trace_id:'trace', ops, tensors:Object.fromEntries(tensors.map(t => [t.tensor_id,t])),
  tokens:['春','天','来'].map((display,i) => ({id:i+4,display})),
}) as unknown as TraceSummary;
const signal = () => new AbortController().signal;
afterEach(() => vi.restoreAllMocks());

it('当前后端目录的每种操作只有一个场景族；新类型进入通用切片', async () => {
  const fs = await vi.importActual<{readFileSync(path: URL, encoding:'utf8'): string}>('node:fs');
  const suite = new URL(import.meta.url);
  const catalog = fs.readFileSync(new URL('../../../backend/app/tracer/ops_catalog.py', suite), 'utf8');
  const explicit = [...catalog.matchAll(/^\s*"([^"]+)": Operation\(/gm)].map(m => m[1]);
  const subOps = [...catalog.split('_FFN = {')[1].split('for _key')[0].matchAll(/^\s*"(\w+)": \(/gm)].map(m => m[1]);
  const known = [...explicit, ...subOps.flatMap(s => ['ffn.'+s, 'moe.expert.'+s])].sort();
  expect(Object.values(replayFamilies).flat().sort()).toEqual(known);
  expect(known).toEqual([...new Set(known)].sort());
  expect(replayFamily('attn.unseen_projection')).toBe('generic');
  expect(attentionSequence).toHaveLength(7);
});

it('QK 的查询与键选不同词元，PV 的概率与值沿相同的键收缩', () => {
  const qk = op('attn.qk_matmul',['q','k']), pv = op('attn.pv_matmul',['p','v']);
  const heads = ref('head',[2,3,8],['head','token','head_dim']);
  const scores = ref('scores',[2,3,3],['head','query_token','key_token']);
  const tr = trace([qk,pv],[heads,scores]);
  const cell = (o: OpRecord, output: TensorRef, coord: number[], slot: number, input: TensorRef) =>
    operandCoordinate(tr,o,output,coord,o.inputs[slot],input,false,{'page:head_dim':5,'page:key_token':1});
  expect(cell(qk,scores,[1,2,0],0,heads)).toEqual([1,2,5]);
  expect(cell(qk,scores,[1,2,0],1,heads)).toEqual([1,0,5]);
  expect(cell(pv,heads,[1,2,7],0,scores)).toEqual([1,2,1]);
  expect(cell(pv,heads,[1,2,7],1,heads)).toEqual([1,1,7]);
});

it('缩放、掩码和最大值共享 QK 纵轴，单列归约正确标记并读取完整输入行', async () => {
  const axes = ['head','query_token','key_token'];
  const raw = op('attn.qk_matmul', [], 'raw'), scale = op('attn.qk_scale',['x'],'scaled');
  const mask = op('attn.causal_mask',['x'],'masked'), maximum = op('attn.softmax_max',['scores'],'maximum');
  const mats = ['raw','x','scaled','masked','scores'].map(id=>ref(id,[2,3,3],axes,id==='raw'?7:1));
  const tr = trace([raw,scale,mask,maximum],[...mats,ref('maximum',[2,3,1],['head','query_token','singleton'])]);
  const slicer = vi.spyOn(client, 'fetchTensorSlice').mockResolvedValue({
    tensorId:'scores',tensorShape:[2,3,3],sliceShape:[3],offsets:[0],minFinite:-1,maxFinite:2,data:Float32Array.of(-1,2,-Infinity),
  });
  for (const step of [scale,mask,maximum]) {
    const plan = await buildReplayScene({trace:tr,op:step,slot:0,coord:step===maximum?[1,1,0]:[1,1,2],cursor:{}},undefined,signal());
    expect(plan.planes.find(p=>p.role==='output')?.scale).toBe(7);
    expect(plan.planes[0].scale).toBe(7);
    if (step===maximum) expect(plan.planes[0]).toMatchObject({coord:[1,1,1],highlights:[[1,1,1]]});
  }
  expect(slicer).toHaveBeenCalledWith('scores',{fixed_axes:[1,1],col_start:0,col_end:3});
  expect(summarizeAttentionRow(Float32Array.of(.25,.75,0)).sum).toBe(1);
});

it('大概率行分块读取；窗口之外的项也参与归约，终止后的读数被丢弃', async () => {
  const p = ref('p',[2,3,65538],['head','query_token','key_token']);
  const a = new AbortController();
  const read = vi.spyOn(client,'fetchTensorSlice').mockImplementation(async (_id, opts) => {
    const offset=opts!.col_start!, end=opts!.col_end!, data = new Float32Array(end-offset);
    data[data.length-1] = offset === 0 ? .25 : .75;
    return {tensorId:'p', tensorShape:p.shape, sliceShape:[data.length], offsets:[offset], minFinite:0,maxFinite:1,data};
  });
  expect(summarizeAttentionRow(await readFullKeyRow(p,0,1,signal()))).toEqual({count:65538,sum:1,max:.75,maxIndex:65537});
  expect(read).toHaveBeenCalledTimes(2);
  read.mockImplementationOnce(async () => {
    a.abort();
    return {tensorId:'p',tensorShape:p.shape,sliceShape:[1],offsets:[0],minFinite:0,maxFinite:0,data:Float32Array.of(0)};
  });
  await expect(readFullKeyRow(p,0,1,a.signal)).rejects.toThrow();
});

it('MoE 使用原句词元对应的专家局部行，忽略本词元未经过的专家', () => {
  const active = op('moe.expert.down_proj', ['x'],'expert_2');
  active.attributes = {expert_idx:2,routed_tokens:[0,2]};
  const merge = op('moe.weighted_combine',['expert_2'],'residual');
  const e = ref('expert_2',[2,8],['routed_token','hidden']), out=ref('residual',[3,8],['token','hidden']);
  const tr=trace([active,merge],[e,out]);
  expect(originalRoutedToken(active,1)).toBe(2);
  expect(operandCoordinate(tr,merge,out,[2,5],merge.inputs[0],e,false,{})).toEqual([1,5]);
  expect(operandCoordinate(tr,merge,out,[1,5],merge.inputs[0],e,false,{})).toBeNull();
});

it('复制头和拼接头映射原始坐标，查表使用记录的词元 ID', () => {
  const copy = op('attn.gqa_repeat_k',['x']), cat=op('attn.concat_heads',['x']), emb=op('embed_lookup',['ids']);
  copy.attributes.n_rep=2;
  const tr=trace([copy,cat,emb],[]);
  const kv = ref('kv',[2,3,8],['kv_head','token','head_dim']), h=ref('h',[4,3,8],['head','token','head_dim']);
  const flat=ref('flat',[3,32],['token','attention_feature']);
  expect(operandCoordinate(tr,copy,h,[3,2,7],copy.inputs[0],kv,false,{})).toEqual([1,2,7]);
  expect(operandCoordinate(tr,cat,flat,[2,27],cat.inputs[0],h,false,{})).toEqual([3,2,3]);
  expect(operandCoordinate(tr,emb,flat,[2,7],{slot:'weight',tensor_id:'snap:w'},ref('snap:w',[100,32],['vocab','hidden']),true,{})).toEqual([6,7]);
});

it('Top-K 两个输出分别绑定编号与权重，并且使用实际入选顺序定位专家概率', async () => {
  const top = op('moe.topk_select',['probs']);
  top.outputs = ['weights','indices'].map(slot => ({slot,tensor_id:slot}));
  const tr = trace([top],[ref('probs',[3,4],['token','expert']),
    ...top.outputs.map(s=>ref(s.tensor_id,[3,2],['token','selected_expert']))]);
  const evidence: MoERouteResult = {kind:'moe_route', token_idx:2,dim_idx:1, output_coord:[2,1], output_slot:'indices',
    output_value:1,special:null,numerical_error:0,reconstructed_sum:1,formula_substituted:'',
    expert_logits:[0,0,0,0],expert_probs:[.1,.3,.1,.5],selected_experts:[3,1],selected_weights:[.625,.375],
    expert_outputs_at_dim:[],combined_value:null};
  for (const [i, s] of top.outputs.entries()) {
    const plan=await buildReplayScene({trace:tr,op:top,slot:i,coord:[2,1],cursor:{}},
      {...evidence,output_slot:s.slot,output_value:i===0?.375:1},signal());
    expect(plan.planes.filter(p=>p.role==='output').map(p=>p.ref.tensor_id)).toEqual([s.tensor_id]);
    expect(plan.planes[0]).toMatchObject({coord:[2,1],highlights:[[2,3],[2,1]]});
  }
});

it('旋转几何使用返回的同一维度对与真实弧度，采样终点只取本次 next_token', async () => {
  const r=op('attn.rope_q',['x','cos','sin']);
  const heads=ref('x',[2,3,8],['head','token','head_dim']);
  const tr=trace([r],[heads, {...heads,tensor_id:'out'}, ...['cos','sin'].map(id=>ref(id,[3,8],['token','head_dim']))]);
  const cell: RoPEResult={kind:'rope',head_idx:1,token_idx:2,pair_idx:1,dim_a:1,dim_b:5,x_a:2,x_b:4,theta:.5,
    angle:1,cos:Math.cos(1),sin:Math.sin(1),out_a:-2.28528,out_b:3.84415,output_coord:[1,2,5],output_slot:'out',
    output_value:3.84415,special:null,formula_substituted:'',reconstructed_sum:3.84415,numerical_error:0};
  const rope=await buildReplayScene({trace:tr,op:r,coord:[1,2,5],cursor:{},slot:0},cell,signal());
  expect(rope.rotation).toEqual({x:2,y:4,outX:cell.out_a,outY:cell.out_b,angle:1});
  expect(rope.planes[0].highlights).toEqual([[1,2,1],[1,2,5]]);
  const final=op('sampling.final_probs',['scores']);
  const sampled=trace([final],['scores','out'].map(id=>ref(id,[32],['vocab'])));
  sampled.next_token={...sampled.next_token,sampled_token_id:9,sampled_token_text:'开',sampled_prob:.196};
  const plan=await buildReplayScene({trace:sampled,op:final,coord:[3],cursor:{},slot:0},undefined,signal());
  expect(plan.planes.at(-1)).toMatchObject({coord:[3],highlights:[[9]]});
  expect(plan.facts?.some(f=>f.value.includes('开'))).toBe(true);
});

it('未来出现的新算子使用通用切片并保留自己的被选输出，不替换成前一步', async () => {
  const previous=op('attn.qk_matmul',[],'earlier'), extra=op('future.transform',['x'],'own');
  const tr=trace([previous,extra],['earlier','x','own'].map(id=>ref(id,[3,8],['token','hidden'])));
  const ctx={trace:tr,op:extra,slot:0,coord:[1,4],cursor:{}};
  const plan=await buildReplayScene(ctx,undefined,signal());
  expect(plan.family).toBe('generic');
  expect(plan.planes.map(p=>p.ref.tensor_id)).toEqual(['x','own']);
  expect(plan.planes.at(-1)?.coord).toEqual([1,4]);
});
