import { describe, expect, it } from 'vitest';
import type { OpRecord, TensorRef, TraceSummary } from '../types/api';
import { buildConfiguredStructure, buildModelStructure } from '../components/macro/modelStructure';
import type { StructureStage } from '../components/macro/structureTypes';

type Binding = [slot: string, tensor: string, original?: string];
function tape() {
  const trace: Pick<TraceSummary,'ops'|'tensors'> = {ops:[],tensors:{}};
  function record(layer: number | null, block: string, kind: string, out: string, inputs: Binding[] = [],
    shape = [3,8], axes = ['token','hidden'], attributes: Record<string,unknown> = {}) {
    const tensor: TensorRef = {tensor_id:out,name:out,role:'activation',shape,axis_names:axes,dtype:'float32',stats:null};
    trace.tensors[out] = tensor;
    const op: OpRecord = {op_index:trace.ops.length,op_id:'op_'+out,op_type:kind,display_name:kind,category:'test',
      layer_idx:layer,block,parent_group:block,formula_latex:'',zh_explain:'测试记录',
      source_ref:{file:'test',start_line:1,end_line:1},inputs:inputs.map(([slot,tensor_id,source_tensor_id]) =>
        ({slot,tensor_id,source_tensor_id})),outputs:[{slot:'out',tensor_id:out}],params:[],attributes,
      supports_provenance:false,duration_ms:0,
      delta:{comparable:false,input_tensor_id:null,output_tensor_id:null,delta_tensor_id:null,l2_diff:null,mean_abs_diff:null,
        max_abs_diff:null,cosine_similarity:null,norm_ratio:null,top_changed:null}};
    trace.ops.push(op);
    return op;
  }
  return {trace,record};
}

const edge = (stage: StructureStage, from: string, to: string, kind: 'flow'|'route'|'residual' = 'flow') =>
  stage.edges.some(link => link.from === stage.id+'/'+from && link.to === stage.id+'/'+to && link.kind === kind);

describe('可剖开的模型结构', () => {
  it('刚加载的稠密模型依真实配置建层，所有阶段都可以在没有推理数据时查看', () => {
    const model = buildConfiguredStructure({num_hidden_layers:4,num_attention_heads:8,num_key_value_heads:2,use_moe:false})!;
    expect(model.hasTrace).toBe(false);
    expect(model.stages.map(s=>s.kind)).toEqual(['embedding','layer','layer','layer','layer','finalNorm','vocabulary','sampling']);
    expect(model.opLocation.size).toBe(0);
    const layer=model.stages[4];
    expect(layer.label).toBe('第 4 层');
    expect(layer.parts.filter(p=>p.kind==='head').map(p=>p.kvHeadIndex)).toEqual([0,0,0,0,1,1,1,1]);
    expect(edge(layer,'input','after-attention','residual') && edge(layer,'after-attention','after-ffn','residual')).toBe(true);
    expect(edge(layer,'gate','mix') && edge(layer,'up','mix')).toBe(true);
    expect(layer.parts.some(p=>p.kind==='expert')).toBe(false);
    for(const part of model.stages.flatMap(s=>[s,...s.parts])) {
      expect(part.opIds).toEqual([]);
      expect(part.opId).toBeUndefined();
      expect(part.tensorId).toBeUndefined();
    }
  });

  it('配置态 MoE 保留所有专家且不推断命中，缺少层数或专家数量时不构造模型', () => {
    const config = {num_hidden_layers:1,num_attention_heads:2,num_key_value_heads:null,use_moe:true,num_experts:5};
    const model = buildConfiguredStructure(config)!;
    expect(model.kvHeads).toBe(2);
    const layer=model.stages[1], experts=layer.parts.filter(p=>p.kind==='expert');
    expect(experts.map(p=>p.expertIndex)).toEqual([0,1,2,3,4]);
    expect(experts.every(p=>p.description.includes('运行推理后') && !p.opId && !p.tensorId)).toBe(true);
    expect(edge(layer,'router','expert:4','route') && edge(layer,'postNorm','expert:4') &&
      edge(layer,'expert:4','combine') && edge(layer,'combine','after-ffn')).toBe(true);
    expect(buildConfiguredStructure({...config, num_hidden_layers:undefined})).toBeUndefined();
    expect(buildConfiguredStructure({...config, num_experts:undefined})).toBeUndefined();
    expect(buildConfiguredStructure({...config, num_key_value_heads:3})).toBeUndefined();
  });

  it('按真实阶段和层号建整机，每一个算子都可以回到实际部件', () => {
    const {trace,record} = tape();
    record(null,'embedding','embed_lookup','embed');
    record(0,'input_layernorm','rmsnorm.scale','first',[['x','embed']]);
    record(1,'input_layernorm','rmsnorm.scale','second',[['x','first']]);
    const extra = record(1,'custom','extension.operator','extra',[['x','second']]);
    record(null,'final_norm','rmsnorm.scale','final',[['x','extra']]);
    record(null,'lm_head','lm_head.proj','logits',[['x','final']]);
    record(null,'sampling','sampling.final_probs','sample',[['x','last-position','logits']]);
    const model = buildModelStructure({...trace,ops:[...trace.ops].reverse()});
    expect(model.hasTrace).toBe(true);
    expect(model.stages.map(s=>s.kind)).toEqual(['embedding','layer','layer','finalNorm','vocabulary','sampling']);
    expect(model.stages.slice(1,3).map(s=>s.label)).toEqual(['第 1 层','第 2 层']);
    expect(model.opLocation.size).toBe(trace.ops.length);
    for (const op of trace.ops) {
      const loc = model.opLocation.get(op.op_id)!;
      const stage = model.stages.find(s=>s.id===loc.stageId)!;
      expect((loc.partId ? stage.parts.find(p=>p.id===loc.partId)! : stage).opIds).toContain(op.op_id);
    }
    expect(model.stages[2].parts.find(p=>p.opId===extra.op_id)?.kind).toBe('other');
    expect(model.edges.at(-1)).toEqual({from:'stage:lm_head',to:'stage:sampling',kind:'flow'});
  });

  it('查询键值并行分支、头共享和两次残差按张量依赖接线', () => {
    const {trace,record} = tape();
    record(null,'embedding','embed_lookup','x');
    record(0,'input_layernorm','rmsnorm.scale','ln',[['x','x']]);
    record(0,'self_attn','attn.q_proj','q',[['x','ln']]);
    record(0,'self_attn','attn.k_proj','k',[['x','ln']]);
    record(0,'self_attn','attn.v_proj','v',[['x','ln']]);
    record(0,'self_attn','attn.k_norm','kh',[['x','reshaped-k','k']],[2,3,2],['kv_head','token','head_dim']);
    record(0,'self_attn','attn.qk_matmul','qk',[['q','q'],['k','kh']],[4,3,3],['head','query_token','key_token']);
    record(0,'self_attn','attn.softmax_prob','p',[['scores','qk']],[4,3,3],['head','query_token','key_token']);
    const pv = record(0,'self_attn','attn.pv_matmul','pv',[['p','p'],['v','reshaped-v','v']],[4,3,2],['head','token','head_dim']);
    record(0,'self_attn','attn.concat_heads','c',[['x','pv']]);
    record(0,'self_attn','attn.o_proj','o',[['x','c']]);
    record(0,'residual_1','residual.add_attn','r1',[['lhs','x'],['rhs','o']]);
    record(0,'post_attention_layernorm','rmsnorm.scale','n2',[['x','r1']]);
    record(0,'mlp','ffn.gate_proj','gate',[['x','n2']]);
    record(0,'mlp','ffn.up_proj','up',[['x','n2']]);
    record(0,'mlp','ffn.swiglu_mul','mix',[['lhs','gate'],['rhs','up']]);
    record(0,'mlp','ffn.down_proj','down',[['x','mix']]);
    record(0,'residual_2','residual.add_mlp','r2',[['lhs','r1'],['rhs','down']]);
    const model = buildModelStructure(trace,{num_attention_heads:8,num_key_value_heads:8});
    const stage = model.stages[1];
    const heads = stage.parts.filter(p=>p.kind==='head');
    expect([model.heads,model.kvHeads]).toEqual([4,2]);
    expect(heads.map(p=>p.kvHeadIndex)).toEqual([0,0,1,1]);
    expect(heads.every(p=>p.opId===pv.op_id && p.tensorId==='pv')).toBe(true);
    for (const inlet of ['query','key','value']) for (const h of heads)
      expect(edge(stage,inlet,'head:'+h.headIndex)).toBe(true);
    expect(edge(stage,'query','key')).toBe(false);
    expect(edge(stage,'head:0','head:1')).toBe(false);
    expect(edge(stage,'input','after-attention','residual')).toBe(true);
    expect(edge(stage,'after-attention','after-ffn','residual')).toBe(true);
    expect(stage.edges.filter(e=>e.kind==='residual')).toHaveLength(2);
    expect(stage.parts.find(p=>p.kind==='other')?.tensorId).toBe('x');
    expect(edge(stage,'gate','mix') && edge(stage,'up','mix') && edge(stage,'mix','down')).toBe(true);
    expect(stage.parts.some(p=>p.kind==='expert')).toBe(false);
  });

  it('保留全部已配置专家的物理通路，只给实际调用的专家绑定算子和输出', () => {
    const {trace,record} = tape();
    record(2,'post_attention_layernorm','rmsnorm.scale','ln');
    record(2,'mlp_moe','moe.router_logits','logits',[['x','ln']],[3,4],['token','expert']);
    record(2,'mlp_moe','moe.topk_select','weights',[['probs','logits']],[3,1],['token','selected_expert']);
    const attrs = {expert_idx:2,routed_tokens:[0,1,2]};
    const up = record(2,'mlp_moe','moe.expert.up_proj','up',[['x','routed-only','ln']],[3,16],['routed_token','intermediate'],attrs);
    const out = record(2,'mlp_moe','moe.expert.down_proj','down',[['x','up']],[3,8],['routed_token','hidden'],attrs);
    record(2,'mlp_moe','moe.weighted_combine','mix',[['weights','weights'],['expert_2','down']]);
    const model=buildModelStructure(trace,{num_experts:8});
    const stage=model.stages[0], experts=stage.parts.filter(p=>p.kind==='expert');
    expect(experts.map(e=>e.expertIndex)).toEqual([0,1,2,3]);
    expect(experts[2].opIds).toEqual([up.op_id,out.op_id]);
    expect(experts[2].tensorId).toBe('down');
    for (const expert of experts) {
      expect(edge(stage,'router','expert:'+expert.expertIndex,'route')).toBe(true);
      expect(edge(stage,'postNorm','expert:'+expert.expertIndex)).toBe(true);
      expect(edge(stage,'expert:'+expert.expertIndex,'combine')).toBe(true);
      if (expert.expertIndex !== 2) {
        expect(expert.opIds).toEqual([]);
        expect(expert.opId).toBeUndefined();
        expect(expert.tensorId).toBeUndefined();
      }
    }
    expect(edge(stage,'postNorm','expert:2')).toBe(true);
    expect(edge(stage,'router','expert:2')).toBe(false);
  });
});
