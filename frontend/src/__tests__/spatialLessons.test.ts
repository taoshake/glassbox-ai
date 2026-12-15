import { afterEach, describe, expect, it, vi } from 'vitest';
import { MOUSE, TOUCH } from 'three';
import katex from 'katex';
import type { MatmulResult, OpRecord, TensorRef, TraceSummary } from '../types/api';
import type { BackwardTraceSummary } from '../types/extended';
import * as client from '../api/client';
import { cameraGestures } from '../components/common/CameraGestures';
import { replayFamilies } from '../components/micro/replay/replayScenes';
import { componentFormula } from '../components/spatial/componentFormula';
import { forwardLessons, initialLesson, mathLessons, normalizeSelection, startingSelection, stepLabel } from '../components/spatial/lessons';
import { chapterIndex, darkColors, lightColors, paintMath } from '../components/spatial/drawing';
import { flowScene } from '../components/spatial/flowScene';
import { column, flow, projectionAxes, term, windowAround } from '../components/spatial/lessonData';
import { readLesson } from '../components/spatial/readLesson';
import type { LessonData, Selection, Vectors } from '../components/spatial/spatialTypes';
import { focusFactor, normLens, vectorFrame, vectorScene } from '../components/spatial/vectorScene';
import type { StructurePart } from '../components/macro/structureTypes';

const makeOp=(type:string,index=0):OpRecord=>({
  op_index:index,op_id:type+index,op_type:type,layer_idx:0,display_name:type,category:'',block:'block',parent_group:'',
  attributes:{},inputs:[],params:[],outputs:[{slot:'out',tensor_id:type+index}],supports_provenance:true,
  source_ref:{file:'test',start_line:0,end_line:0},duration_ms:0,zh_explain:'',formula_latex:'',
  delta:{comparable:false,input_tensor_id:null,output_tensor_id:null,delta_tensor_id:null,l2_diff:null,
    mean_abs_diff:null,max_abs_diff:null,cosine_similarity:null,norm_ratio:null,top_changed:null}
});
const ref=(tensor_id:string,shape=[4,3,8],axis_names=['head','token','head_dim']):TensorRef=>({
  tensor_id,name:tensor_id,axis_names,shape,role:'activation',dtype:'float32',stats:null
});
const token=(display:string,id:number)=>({id,display,token:display,utf8_bytes:[],byte_length:0});
const makeTrace=(ops:OpRecord[]):TraceSummary=>({
  trace_id:'record',model_id:'model',text:'我爱数学',ops,total_ops:ops.length,timing_ms:0,
  tensors:Object.fromEntries(ops.map(op=>[op.op_id,ref(op.op_id)])),
  tokens:['我','爱','数学'].map(token),next_token:{...token('。',5),sampled_token_id:5,sampled_token_text:'。',sampled_prob:.7,prob:.7,top_candidates:[]}
});
const cursor:Selection={head:2,token:1,key:2,dim:7,row:0,term:0};
const controller=()=>new AbortController().signal;
const examplePart:StructurePart={id:'layer:0/head:0',label:'注意力头 1',kind:'head',layer:0,description:'',opIds:[]};
const scalar=(coord:number[],v:number)=>({output_slot:'out',output_coord:coord,output_value:v,reconstructed_sum:v,
  formula_substituted:'',special:null,numerical_error:0});
function pv(coord:number[]):MatmulResult {
  const a=coord[2]+1;
  return {...scalar(coord,a+1.5),kind:'matmul',a_label:'p',b_label:'v',k_len:3,
    a_values:[.25,.75,0],b_values:[a,a+2,7],products:[a*.25,(a+2)*.75,0],cumsum:[a*.25,a+1.5,a+1.5],
    top_positive:[],top_negative:[]};
}
function validMath(data:LessonData){
  for(const step of data.steps)for(const colors of [darkColors,lightColors]){
    expect(()=>katex.renderToString(paintMath(step.formula,colors),{throwOnError:true,strict:'error'})).not.toThrow();
  }
}
afterEach(()=>vi.restoreAllMocks());

describe('结构相机和运算选择',()=>{
  it('左键与单指都能切换平移，右键和双指一直可平移',()=>{
    const orbit=cameraGestures('orbit'),pan=cameraGestures('pan');
    expect(orbit.mouseButtons.LEFT).toBe(MOUSE.ROTATE);
    expect(orbit.touches.ONE).toBe(TOUCH.ROTATE);
    expect(pan.mouseButtons.LEFT).toBe(MOUSE.PAN);
    expect(pan.touches.ONE).toBe(TOUCH.PAN);
    for(const item of [pan,orbit]){
      expect(item.enablePan&&item.screenSpacePanning).toBe(true);
      expect(item.mouseButtons.RIGHT).toBe(MOUSE.PAN);
      expect(item.touches.TWO).toBe(TOUCH.DOLLY_PAN);
    }
  });
  it('前向目录每一种运算都进入唯一讲解，重复模块按层及专家分开',()=>{
    const types=Object.values(replayFamilies).flat();
    const trace=makeTrace(types.map((t,i)=>makeOp(t,i)));
    for(const op of trace.ops)if(op.op_type.startsWith('moe.expert.'))op.attributes.expert_idx=2;
    const lessons=forwardLessons(trace);
    expect(lessons.flatMap(l=>l.members).sort()).toEqual(trace.ops.map(o=>o.op_id).sort());
    for(const op of trace.ops){
      const source={trace,op,part:examplePart};
      expect(initialLesson(source,lessons)?.members).toContain(op.op_id);
      const formula=componentFormula(source);
      expect(formula).toBeTruthy();
      expect(()=>katex.renderToString(formula!,{strict:'error'})).not.toThrow();
    }
    const same=makeTrace([makeOp('rmsnorm.pow2'),makeOp('rmsnorm.pow2',1),
      makeOp('rmsnorm.scale',2),makeOp('rmsnorm.scale',3)]);
    same.ops[0].layer_idx=same.ops[3].layer_idx=1;
    const pair=forwardLessons(same);
    expect(pair[1].members).toEqual([same.ops[0].op_id,same.ops[3].op_id]);
    expect(stepLabel(pair[1],same)).toBe('第 1、4 步');
    expect(stepLabel(pair[0],same)).toBe('第 2–3 步');
  });
  it('从头和整层进入不同运算，保留指定的词元和实际头号',()=>{
    const ops=[makeOp('attn.pv_matmul'),makeOp('residual.add_attn',1)];
    const trace=makeTrace(ops),lessons=forwardLessons(trace);
    const fromHead={trace,part:{...examplePart,headIndex:3},op:ops[0]};
    expect(initialLesson(fromHead,lessons)?.kind).toBe('values');
    expect(startingSelection(fromHead,lessons[0])).toMatchObject({head:3,token:1});
    expect(startingSelection({...fromHead,token:0},lessons[0]).token).toBe(0);
    expect(initialLesson({trace,part:{...examplePart,id:'layer:0',kind:'layer'}},lessons)?.kind).toBe('residual');
    expect(initialLesson({trace,op:makeOp('unknown')},lessons)).toBeUndefined();
  });
  it('转到专家后只提供本次命中的词元，在原句和专家行之间映射',async()=>{
    const op=makeOp('moe.expert.down_proj'),trace=makeTrace([op]);
    op.attributes={routed_tokens:[0,2],expert_idx:3};
    const lesson=forwardLessons(trace)[0];
    expect(normalizeSelection({trace},lesson,cursor).token).toBe(0);
    const mock=vi.spyOn(client.api,'provenance').mockImplementation(async(_id,_op,b)=>pv(b.output_coord));
    const data=await readLesson({trace},lesson,{...cursor,token:2},controller());
    expect(mock.mock.calls[0][2].output_coord).toEqual([1,7]);
    expect(data.target?.coord).toEqual([1,7]);
    validMath(data);
  });
});

describe('一次记录中的真实读数',()=>{
  it('加权求和沿三个原始分量取数，端点、权重和被遮位置与返回内容一致',async()=>{
    const op=makeOp('attn.pv_matmul'),trace=makeTrace([op]);
    const mock=vi.spyOn(client.api,'provenance').mockImplementation(async(_id,_op,b)=>pv(b.output_coord));
    const data=await readLesson({trace},forwardLessons(trace)[0],cursor,controller());
    expect(mock.mock.calls.map(([id,k,b])=>[id,k,b.output_slot,b.output_coord]))
      .toEqual([7,0,1].map(i=>['record',op.op_id,'out',[2,1,i]]));
    if(data.scene.kind!=='vectors')throw new Error();
    const {terms,result}=data.scene;
    expect(terms[0].product).toEqual([2,.25,.5]);
    expect(terms[1].start).toEqual(terms[0].product);
    expect(terms[2].start).toEqual(result.value);
    expect(terms[2].factor).toBe(0);
    expect(result.value).toEqual([9.5,2.5,3.5]);
    expect(data.target?.coord).toEqual([2,1,7]);
    validMath(data);
  });
  it('中断、过期坐标和缺失的输出槽都无法生成场景',async()=>{
    const op=makeOp('attn.pv_matmul'),trace=makeTrace([op]);
    const lesson=forwardLessons(trace)[0],abort=new AbortController();
    const mock=vi.spyOn(client.api,'provenance').mockImplementation(async(_id,_op,b)=>{abort.abort();return pv(b.output_coord);});
    await expect(readLesson({trace},lesson,cursor,abort.signal)).rejects.toThrow();
    mock.mockResolvedValue(pv([0,0,0]));
    await expect(readLesson({trace},lesson,cursor,controller())).rejects.toThrow('位置');
    mock.mockImplementation(async(_id,_op,b)=>({...pv(b.output_coord),output_slot:'other'}));
    await expect(readLesson({trace},lesson,cursor,controller())).rejects.toThrow('位置');
    op.attributes.surgery_modified=true;
    await expect(readLesson({trace:{...trace,surgery_edited:true}},lesson,cursor,controller())).rejects.toThrow('干预');
  });
  it('用被遮罩的整行检验指数和权重，行最大值只读一个标量',async()=>{
    const types=['qk_scale','qk_matmul','causal_mask','softmax_max','softmax_exp','softmax_prob'];
    const ops=types.map((t,i)=>makeOp('attn.'+t,i));
    const trace=makeTrace(ops);
    for(const op of ops)trace.tensors[op.op_id]=ref(op.op_id,[4,3,op===ops[3]?1:3],
      ['head','query_token',op===ops[3]?'singleton':'key_token']);
    ops[0].attributes.divisor=2;
    const rows=[[1,1,2],[2,2,4],[1,1,-Infinity],[1],[1,1,0],[.5,.5,0]];
    vi.spyOn(client,'fetchTensorSlice').mockImplementation(async(id,opts)=>{
      expect(opts?.fixed_axes).toEqual([2,1]);
      const data=Float32Array.from(rows[ops.findIndex(o=>o.op_id===id)]);
      return {tensorId:id,tensorShape:trace.tensors[id].shape,sliceShape:[data.length],data,offsets:[0],minFinite:null,maxFinite:null};
    });
    const data=await readLesson({trace},forwardLessons(trace).find(l=>l.kind==='attention')!,cursor,controller());
    expect(data.facts.slice(2).map(f=>f.value)).toEqual([-Infinity,1,0,0,1]);
    expect(data.target?.coord).toEqual([2,1,2]);
    validMath(data);
  });
  it('单专家归一化的权重为 1，同时保留原始概率',async()=>{
    const ops=[makeOp('moe.topk_select'),makeOp('moe.weighted_combine',1)],trace=makeTrace(ops);
    ops[0].attributes.norm_topk_prob=true;
    vi.spyOn(client.api,'provenance').mockResolvedValue({...scalar([1,7],3),kind:'moe_route',token_idx:1,dim_idx:7,
      expert_logits:[0,1],expert_probs:[.3,.7],selected_experts:[1],selected_weights:[1],expert_outputs_at_dim:[3],combined_value:3});
    const data=await readLesson({trace},forwardLessons(trace)[0],cursor,controller());
    expect(data.steps[1].formula).toContain('=1');
    expect(data.facts.slice(2,4).map(f=>f.value)).toEqual([.7,1]);
    validMath(data);
  });
  it('训练损失不使用推理的最后一词分布，训练位置不能指向句尾',async()=>{
    const training:BackwardTraceSummary={backward_id:'train',model_id:'m',text:'春夏秋',backward_ops:[],adamw_params:[],
      tensors:{},grad_global_norm_after_clip:0,grad_global_norm_before_clip:0,clip_coef:1,
      tokens:['春','夏','秋'].map(token),per_token_loss:[
      {target_token:token('夏',1),target_prob:.25,nll_loss:Math.log(4)},
      {target_token:token('秋',2),target_prob:.5,nll_loss:Math.log(2)},
    ],ce_loss:Math.log(8)/2,aux_loss:0,total_loss:Math.log(8)/2};
    const source={training,phase:'loss' as const},lesson=mathLessons(source)[0];
    expect(lesson.tokens).toEqual([0,1]);
    const data=await readLesson(source,lesson,cursor,controller());
    expect(data.facts[0].value).toBe('秋');
    expect(data.facts[1].value).toBe(.5);
    validMath(data);
  });
  it('从训练钩子对应的输入输出找到两条残差，缺少后续输入时不猜测',()=>{
    const training:BackwardTraceSummary={backward_id:'train',model_id:'m',text:'春夏秋',adamw_params:[],
      grad_global_norm_after_clip:0,grad_global_norm_before_clip:0,clip_coef:1,
      tokens:['春','夏','秋'].map(token),per_token_loss:[],ce_loss:0,aux_loss:0,total_loss:0,
      tensors:{},backward_ops:['final_norm','mlp','post_ln','self_attn','input_ln'].map((block,op_index)=>({
        block,op_index,name:block,layer_idx:block==='final_norm'?null:0,op_id:block,formula_latex:'',zh_explain:'',
        forward_input_tensor_id:block+'_in',forward_output_tensor_id:block+'_out',
        grad_input_tensor_id:null,grad_output_tensor_id:block+'_grad',param_grads:[],
      }))};
    for(const op of training.backward_ops)for (const id of [op.forward_input_tensor_id!,op.forward_output_tensor_id!]){
      training.tensors[id]=ref(id,[1,3,8],['batch','token','hidden']);
    }
    const source={training,phase:'forward' as const};
    const layers=mathLessons(source).filter(l=>l.kind==='residual');
    expect(layers.map(l=>l.residual)).toEqual([
      ['input_ln_in','self_attn_out','post_ln_in'],['post_ln_in','mlp_out','final_norm_in']
    ]);
    delete training.tensors.post_ln_in;
    expect(mathLessons(source).some(l=>l.kind==='residual')).toBe(false);
  });
});

describe('镜头与空间运算',()=>{
  it('短向量不重复分量，长序列窗口保留原编号和当前项',()=>{
    expect(projectionAxes(2,1)).toEqual([1,0]);
    expect(projectionAxes(1,0)).toEqual([0]);
    expect(windowAround(2048,2047,4)).toEqual([2044,2045,2046,2047]);
    expect([0,.5,1].map(chapterIndex)).toEqual([0,1,2]);
  });
  it('平移向量不改变其长度和方向，最终箭头使用记录的输出',()=>{
    const scene:Vectors={kind:'vectors',mode:'add',axes:['0','1','2'],
      terms:[term('输入','H','cyan',[1,0,0]),term('更新','Y','pink',[0,2,0])],result:term('结果','R','gold',[1,2,0])};
    const start=vectorScene(scene,0),mid=vectorScene(scene,.5),end=vectorScene(scene,1);
    const tip=(s:typeof mid,color:string)=>s.strokes.find(v=>v.cone&&v.ink===color)!.b;
    const b=tip(start,'pink'),a=tip(mid,'cyan'),sum=tip(mid,'pink');
    expect(sum).toEqual([a[0],b[1],0]);
    expect(tip(end,'gold')).toEqual(sum);
    expect(start.strokes.find(s=>s.cone&&s.ink==='gold')).toBeUndefined();
    const zeros={...scene,terms:scene.terms.map(t=>term('',t.symbol,t.ink,[0,0,0])),result:term('','R','gold',[0,0,0])};
    expect(vectorFrame(zeros).target.toArray().every(Number.isFinite)).toBe(true);
  });
  it('只在已返回的累加项之间切换，不把插值显示为数值',()=>{
    const scene=flow([0,1],0,[column('输入','x','cyan',[1,3]),column('权重','y','pink',[1,1]),
      column('乘积','u','mint',[1,3])],['×','≈'],{collect:{value:4,operator:'Σ',label:'记录',cumulative:[1,4]}});
    const values=[.71,.72,.78,1].map(t=>flowScene(scene,t).labels.find(l=>l.ink==='gold'&&l.role==='value')?.text);
    expect(values).toEqual(['1','1','4','4']);
  });
  it('局部放大会保留数值，进入求和或归一化时全图使用同一倍率',()=>{
    const input=term('输入','x','cyan',[.01,0,0]),result=term('输出','y','gold',[1,0,0]);
    const norm:Vectors={kind:'vectors',mode:'normalize',terms:[input],axes:['0','1','2'],intermediate:result,result};
    expect(normLens(norm,0)).toBeGreaterThan(10);
    expect(normLens(norm,.5)).toBe(1);
    const weighted:Vectors={...norm,mode:'weight',terms:[{...result,factor:.01,product:input.value,start:[0,0,0]}],result:input};
    expect(focusFactor(weighted)).toBeGreaterThan(1);
    expect(vectorFrame(weighted,1).width).toBeLessThan(vectorFrame(weighted).width);
    expect(input.value).toEqual([.01,0,0]);
    expect(result.value).toEqual([1,0,0]);
  });
});
