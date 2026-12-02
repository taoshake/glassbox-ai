import { describe, expect, it } from 'vitest';
import type { BackwardOpRecord, BackwardTraceSummary } from '../types/extended';
import { buildConfiguredStructure } from '../components/macro/modelStructure';
import { buildTrainingMachine, parameterStages, readingFor, trainingOwner, weightsForPart } from '../components/backprop/trainingStructure';

const base = buildConfiguredStructure({num_hidden_layers:2, num_attention_heads:4, num_key_value_heads:2, use_moe:true, num_experts:4})!;
const shared = 'model.embed_tokens.weight';
const query = 'model.layers.0.self_attn.q_proj.weight';
const key = 'model.layers.0.self_attn.k_proj.weight';
function module(id: string, layer: number | null, block: string, names: string[]): BackwardOpRecord {
  return {op_index:0,op_id:id,name:id,layer_idx:layer,block,formula_latex:'',zh_explain:'',
    grad_output_tensor_id:'sample:grad:'+id,grad_input_tensor_id:'sample:inputGrad:'+id,
    forward_input_tensor_id:'sample:input:'+id,forward_output_tensor_id:'sample:output:'+id,
    param_grads:names.map(name=>({param_name:name,grad_tensor_id:'sample:'+name,grad_l2_norm:1,grad_max_abs:1}))};
}
const attention = module('model.layers.0.self_attn',0,'self_attn',[query,key]);
const record: BackwardTraceSummary = {model_id:'mdl',backward_id:'sample',text:'',tokens:[],ce_loss:1,aux_loss:.05,total_loss:1.05,per_token_loss:[],
  grad_global_norm_before_clip:1,grad_global_norm_after_clip:1,clip_coef:1,
  backward_ops:[module('loss.cross_entropy',null,'loss',[]),module('lm_head',null,'lm_head',[shared]),attention,
    module('model.embed_tokens',null,'embed_tokens',[shared])],tensors:{},
  adamw_params:[{param_name:shared,shape:[32,32],update_norm:1,grad_norm:1,update_to_weight_ratio:.1,
    w_old_tensor_id:'sample:before',w_new_tensor_id:'sample:after',m_tensor_id:'sample:m',
    v_tensor_id:'sample:v',grad_tensor_id:'sample:grad',delta_w_tensor_id:'sample:delta'}]};

describe('训练整机结构与同次磁带', () => {
  it('加载配置即可拆层，训练输出通向损失，并保留优化器', () => {
    const forward=buildTrainingMachine(base,'forward');
    expect(forward.stages.map(s=>s.kind)).toEqual(['embedding','layer','layer','finalNorm','vocabulary','loss','optimizer']);
    expect(forward.stages[1].parts.filter(p=>p.kind==='head')).toHaveLength(4);
    const expert = forward.stages[1].parts.find(p=>p.kind==='expert')!;
    expect(expert.opIds).toEqual([]);
    expect(readingFor(expert,'forward')).toBeUndefined();
    const objective=buildTrainingMachine(base,'loss',record);
    expect(objective.edges).toContainEqual({from:'stage:lm_head',to:'training:loss',kind:'flow'});
    expect(objective.edges).toContainEqual({from:'layer:0',to:'training:loss',kind:'route'});
    expect(objective.stages.at(-2)?.parts.find(p=>p.id.endsWith('/aux'))?.label).toBe('辅助损失');
  });

  it('原地保留模型层位置，将层间、层内和两条残差的数据流反向', () => {
    const forward=buildTrainingMachine(base,'forward',record);
    const backward=buildTrainingMachine(base,'backward',record);
    expect(forward.stages.map(s=>s.id)).toEqual(backward.stages.map(s=>s.id));
    expect(backward.edges).toContainEqual({from:'training:loss',to:'stage:lm_head',kind:'gradient'});
    expect(backward.edges).toContainEqual({from:'layer:1',to:'layer:0',kind:'gradient'});
    const layer = backward.stages[1];
    expect(layer.edges.filter(e=>e.kind==='residual')).toHaveLength(2);
    for(const e of forward.stages[1].edges.filter(e=>e.kind==='residual'))
      expect(layer.edges).toContainEqual({from:e.to,to:e.from,kind:'residual'});
    // Discrete choices are not differentiable gradient edges.
    expect(layer.edges.some(e=>e.from.includes('expert:') && e.to.endsWith('/router'))).toBe(false);
  });

  it('头与投影读取所属训练模块；共享参数的更新连向两个持有者', () => {
    const backward=buildTrainingMachine(base,'backward',record);
    const layer=backward.stages[1];
    for(const part of layer.parts.filter(p=>p.kind==='head')) {
      expect(trainingOwner(part,record)).toBe(attention);
      expect(readingFor(part,'backward',record)).toEqual({kind:'module',op:attention});
    }
    expect(weightsForPart(layer.parts.find(p=>p.kind==='query')!,record)).toEqual([query]);
    expect(parameterStages(record,shared)).toEqual(['stage:lm_head','stage:embedding']);
    const machine=buildTrainingMachine(base,'update',record,shared);
    expect(machine.edges).toEqual(parameterStages(record,shared).map(to=>({from:'training:optimizer',to,kind:'update'})));
    expect(readingFor(machine.stages.at(-1)!.parts.find(p=>p.id.endsWith('/first')),'update',record))
      .toEqual({kind:'parameter',field:'first'});
    const loss=backward.stages.at(-2)!;
    expect(readingFor(loss.parts.find(p=>p.id.endsWith('/logitsGrad')),'backward',record))
      .toEqual({kind:'module',op:record.backward_ops[0],side:'input'});
  });
});
