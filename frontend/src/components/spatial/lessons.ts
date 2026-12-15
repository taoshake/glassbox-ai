import type { OpRecord, TraceSummary } from '../../types/api';
import { trainPhases, trainingOwner } from '../backprop/trainingStructure';
import { attentionSequence, replayFamily } from '../micro/replay/replayScenes';
import type { Lesson, LessonKind, MathSource, Selection } from './spatialTypes';

export function output(trace: TraceSummary, op: OpRecord, index=0) {
  const ref = trace.tensors[op.outputs[index]?.tensor_id];
  if (!ref) throw new Error('这一步没有可用的输出张量。');
  return ref;
}

const projectionNames: Record<string,string> = {
  'attn.q_proj':'生成查询 Q', 'attn.k_proj':'生成键 K', 'attn.v_proj':'生成值 V',
  'attn.o_proj':'多头输出投影', 'ffn.gate_proj':'门控投影','ffn.up_proj':'前馈上投影',
  'ffn.down_proj':'前馈下投影', 'lm_head.proj':'词表打分', 'moe.router_logits':'专家打分',
};
function lessonInfo(op:OpRecord): [LessonKind,string] | undefined {
  const type=op.op_type;
  switch (type) {
    case 'embed_lookup': return ['embedding','词元查表'];
    case 'attn.qk_matmul': return ['match','查询和键的点积'];
    case 'attn.softmax_prob': return ['attention','从分数到注意力'];
    case 'attn.pv_matmul': return ['values','加权汇集信息'];
    case 'attn.rope_q': case 'attn.rope_k': return ['rotation', type.endsWith('_q') ? '旋转查询 Q' : '旋转键 K'];
    case 'rmsnorm.scale': return ['norm',op.layer_idx === null ? '最终归一化' : op.block==='input_layernorm' ? '输入归一化' : '前馈前归一化'];
    case 'attn.q_norm': case 'attn.k_norm': return ['norm',type.endsWith('q_norm') ? '头内查询归一化' : '头内键归一化'];
    case 'residual.add_attn': return ['residual','注意力残差相加'];
    case 'residual.add_mlp': return ['residual','前馈残差相加'];
    case 'moe.weighted_combine': return ['experts','路由与专家合并'];
    case 'sampling.final_probs': return ['sampling','筛选与选词'];
    case 'attn.gqa_repeat_k': case 'attn.gqa_repeat_v':
      return ['shape',type.endsWith('_k') ? '共享键 K' : '共享值 V'];
    case 'attn.concat_heads': return ['shape','拼接各头的输出'];
  }
  const expert=type.startsWith('moe.expert.') ? '专家 '+op.attributes.expert_idx+' · ' : '';
  if(type.endsWith('.swiglu_mul')) return ['gate',expert+'逐项门控'];
  if(replayFamily(type)==='projection') return ['projection',expert+projectionNames[type.replace('moe.expert.','ffn.')]];
}

function coveredBy(op:OpRecord, candidate:OpRecord) {
  if(op===candidate) return true;
  if(candidate.layer_idx!==op.layer_idx || candidate.block!==op.block ||
    candidate.attributes.expert_idx!==op.attributes.expert_idx) return false;
  const t=candidate.op_type;
  switch(op.op_type){
    case 'attn.softmax_prob': return attentionSequence.slice(1,-1).some(name=>name===t);
    case 'attn.rope_q': return t==='attn.rope_freqs';
    case 'rmsnorm.scale': return t.startsWith('rmsnorm.');
    case 'moe.weighted_combine': return t==='moe.router_softmax'||t==='moe.topk_select';
    case 'sampling.final_probs': return t.startsWith('sampling.');
    default: return op.op_type.endsWith('.swiglu_mul') && (t.endsWith('.sigmoid') || t.endsWith('.silu'));
  }
}

export function forwardLessons(trace:TraceSummary):Lesson[] {
  const lessons:Lesson[]=[];
  const groups = new Map<string,OpRecord[]>();
  const scope = (op:OpRecord)=>[op.layer_idx,op.block,op.attributes.expert_idx].join('/');
  for (const op of trace.ops) {
    const key=scope(op);
    if(!groups.has(key)) groups.set(key,[]);
    groups.get(key)!.push(op);
  }
  const allTokens=trace.tokens.map((_,i)=>i);
  for (const op of trace.ops) {
    const info=lessonInfo(op);
    if(!info || !op.outputs[0])continue;
    const [kind,name]=info, out=output(trace,op);
    const members=groups.get(scope(op))!.filter(o=>coveredBy(op,o)).map(o=>o.op_id);
    const group=op.layer_idx===null ? kind==='embedding' ? '输入' : '输出' : '第 '+(op.layer_idx+1)+' 层';
    const attention=kind==='match'||kind==='attention';
    const candidate=op.op_type==='lm_head.proj';
    const heads=['head','kv_head'].includes(out.axis_names[0]) ? out.shape[0] : undefined;
    const routed=op.attributes.routed_tokens;
    const tokens=kind==='sampling' ? undefined : Array.isArray(routed) ? routed.map(Number) : allTokens;
    const width=attention || kind==='sampling' || candidate ? undefined : out.shape.at(-1);
    lessons.push({id:op.op_id,kind,name,group,layer:op.layer_idx,op,members,tokens,heads,width,candidate});
  }
  return lessons;
}

export function mathLessons(source:MathSource):Lesson[] {
  if ('trace' in source) {
    const lessons=forwardLessons(source.trace);
    if(source.classroom==='lookup')return lessons.filter(l=>l.kind==='embedding');
    if(source.classroom==='attention')return lessons.filter(l=>l.layer===0&&['match','attention','values'].includes(l.kind));
    return lessons;
  }
  const {training,phase,parameter}=source;
  const tokens=training.tokens.map((_,i)=>i), predicted=tokens.slice(0,-1);
  const group=trainPhases.find(p=>p.id===phase)!.title;
  const base={group,layer:null,members:[]};
  if(phase==='update') {
    const p=training.adamw_params.find(o=>o.param_name===parameter);
    return p ? [{...base,id:'update',kind:'update',name:'AdamW 更新',width:p.shape.at(-1),rows:p.shape.length===2?p.shape[0]:undefined}] : [];
  }
  const loss:Lesson={...base,id:'loss',kind:'loss',name:'核对每个预测',tokens:predicted};
  if(phase==='loss') return [loss];
  const backward=phase==='backward';
  const modules=training.backward_ops.flatMap((op):Lesson[]=>{
    if(op.block==='loss')return [{...base,id:op.op_id,kind:backward?'gradient':'loss',
      name:backward?'交叉熵的起点':'下一个词的损失',module:op,tokens:predicted}];
    const id=backward?op.grad_output_tensor_id:op.forward_output_tensor_id;
    const out=id && training.tensors[id];
    if(!out) return [];
    return [{id:op.op_id,kind:'module',name:op.name,layer:op.layer_idx,module:op,tokens,
      width:out.shape.at(-1),members:[],group:op.layer_idx===null ? (op.block==='embed_tokens'?'词嵌入':group) : '第 '+(op.layer_idx+1)+' 层'}];
  });
  if(backward)return modules;
  return modules.reverse().flatMap((lesson):Lesson[]=>{
    const op=lesson.module;
    if(!op||op.layer_idx===null||!['self_attn','mlp'].includes(op.block))return [lesson];
    const layer=op.layer_idx,attn=op.block==='self_attn';
    const inlet=(index:number|null,block:string)=>training.backward_ops
      .find(o=>o.layer_idx===index&&o.block===block)?.forward_input_tensor_id;
    const before=inlet(layer,attn?'input_ln':'post_ln');
    const branch=op.forward_output_tensor_id;
    const after=attn?inlet(layer,'post_ln'):inlet(layer+1,'input_ln')??inlet(null,'final_norm');
    if(!before||!branch||!after)return [lesson];
    const refs=[before,branch,after].map(key=>training.tensors[key]);
    if(refs.some(ref=>!ref||ref.axis_names.join()!=='batch,token,hidden'||ref.shape.join()!==refs[0].shape.join()))
      return [lesson];
    return [lesson,{id:op.op_id+'/residual',kind:'residual',name:attn?'注意力残差相加':'前馈残差相加',
      module:op,layer,members:[],tokens,group:lesson.group,residual:[before,branch,after],width:lesson.width}];
  });
}

export function initialLesson(source:MathSource, lessons:Lesson[]) {
  const {part}=source;
  if ('training' in source) {
    const block=part && trainingOwner(part,source.training);
    const residual=part?.kind==='residual' || part?.kind==='layer';
    const branch=part?.id.endsWith('/after-ffn')?'mlp':'self_attn';
    const module=residual?lessons.find(l=>l.layer===part.layer&&l.module?.block===branch&&
      (source.phase==='backward'||l.kind==='residual')):block&&lessons.find(l=>l.module===block);
    return module ?? (part?.layer!=null ? lessons.find(l=>l.layer===part.layer) : undefined) ?? lessons[0];
  }
  if (part?.kind==='layer' && (!source.op||source.op.op_id===part.opIds[0])) return lessons.find(l=>l.layer===part.layer && l.kind==='residual') ?? lessons[0];
  if (part?.id.endsWith('/input')) return lessons.find(l=>l.layer===part.layer && l.kind==='norm') ?? lessons[0];
  if (source.op) {
    return lessons.find(l=>l.members.includes(source.op!.op_id));
  }
  return lessons.find(l=>l.kind==='values') ?? lessons[0];
}

export function bound(index:number, size:number) {
  return Math.max(0,Math.min(Number.isInteger(index) ? index : 0,size-1));
}

export function startingSelection(source: MathSource, lesson: Lesson):Selection {
  if ('trace' in source && source.selected) return source.selected;
  const trace='trace' in source ? source.trace : undefined;
  const n=trace?.tokens.length ?? 1;
  const token=source.token ?? (lesson.candidate ? n-1 : Math.floor(n/2));
  const key=lesson.kind==='attention' && token+1<n ? token+1 : 0;
  const head=lesson.op && trace && output(trace,lesson.op).axis_names[0]==='kv_head'
    ? source.part?.kvHeadIndex : source.part?.headIndex ?? source.head;
  const candidate='trace' in source ? source.candidateId??source.trace.next_token.sampled_token_id : 0;
  return {token,key,dim:source.dimension ?? 0,head:head ?? 0,row:candidate,term:0};
}

export function normalizeSelection(source:MathSource, lesson:Lesson, selection:Selection):Selection {
  const run='trace' in source?source.trace:source.training;
  const {token,key,head,dim,row,term}=selection;
  const position=lesson.tokens ? lesson.tokens.includes(token) ? token : lesson.tokens[0] ?? 0 : run.tokens.length-1;
  const rowCount=lesson.candidate && 'trace' in source ? output(source.trace,lesson.op!).shape.at(-1)! : lesson.rows ?? 1;
  return {token:position, key:bound(key,run.tokens.length),head:bound(head,lesson.heads ?? 1),
    dim:bound(dim,lesson.width ?? 1),row:bound(row,rowCount),term:Math.max(0,term)};
}

export function stepLabel(lesson:Lesson,trace:TraceSummary) {
  if(!lesson.op)return '';
  const members=new Set(lesson.members);
  const steps=trace.ops.filter(op=>members.has(op.op_id)).map(op=>op.op_index+1);
  if(steps.length>1 && steps.at(-1)!-steps[0]===steps.length-1)
    return '第 '+steps[0]+'–'+steps.at(-1)+' 步';
  return '第 '+steps.join('、')+' 步';
}
