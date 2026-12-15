import type { TraceSummary } from '../../types/api';
import { bound, output } from './lessons';
import { chapter, column, flow, input, intRange, noteForWindow, numberOf, peer, provenance, row, windowAround } from './lessonData';
import type { Lesson, LessonData, Selection } from './spatialTypes';

export async function gating(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const op=lesson.op!,d=p.dim;
  const pos=Array.isArray(op.attributes.routed_tokens) ? op.attributes.routed_tokens.indexOf(p.token) : p.token;
  const get=(ref:ReturnType<typeof input>)=>row(ref,[pos],signal);
  const activation=peer(trace,op,op.op_type.replace('swiglu_mul','silu'));
  const [g,sigmoid,a,u,y]=await Promise.all([
    input(trace,activation,'gate'),input(trace,activation,'sigmoid'),input(trace,op,'lhs'),input(trace,op,'rhs'),output(trace,op),
  ].map(get));
  const indices=windowAround(y.length,d), take=(r:Float32Array)=>indices.map(i=>r[i]);
  return {
    question:'门控怎样改变每个分量？',
    steps:[
      chapter('算出开度','门控分数经过 Sigmoid 得到 0 到 1 之间的开度。分数越高，开度越大。',
        String.raw`s=\sigma(\textcolor{cyan}{G})=\frac{1}{1+e^{-G}}`),
      chapter('乘回原值','把开度乘回原分数，得到激活值。开度为正，激活值仍可以是负数。',String.raw`\textcolor{pink}{A}=\textcolor{cyan}{G}\odot s`),
      chapter('两路相乘','将门控激活和上投影的同一项相乘。这里不把乘积加在一起，每一行都各自留下一个数。',
        String.raw`\textcolor{gold}{Y}=\textcolor{pink}{A}\odot\textcolor{mint}{U}`),
    ],
    scene:flow(indices,d,[column('门控分数','G','cyan',take(g)),column('激活','A','pink',take(a)),
      column('上投影','U','mint',take(u)),column('输出','Y','gold',take(y))],['→','×','='],{choose:'dim'}),
    facts:[{label:'门控分数',value:g[d],ink:'cyan'},{label:'开度',value:sigmoid[d]},{label:'激活值',value:a[d],ink:'pink'},
      {label:'× 上投影',value:u[d],ink:'mint'},{label:'分量 '+d+' 的结果',value:y[d],ink:'gold',highlight:true}],
    target:{id:op.op_id,coord:[pos,d]},note:noteForWindow(indices,y.length)+'⊙ 表示按位置逐项相乘。'
  };
}

export async function experts(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const op=lesson.op!,coord=[p.token,p.dim];
  const r=await provenance(trace,op,coord,'moe_route',signal);
  const n=r.selected_experts.length,active=bound(p.term,n);
  const rows=windowAround(n,active);
  const selection=peer(trace,op,'moe.topk_select');
  const normalized=!!selection.attributes.norm_topk_prob && n>1;
  const single=!!selection.attributes.norm_topk_prob && n===1;
  const w=r.selected_weights.map(numberOf),x=r.expert_outputs_at_dim.map(numberOf);
  const y=numberOf(r.output_value);
  return {
    question:'这个词元交给了哪些专家？',
    steps:[
      chapter('按概率选择','对 '+r.expert_probs.length+' 个专家打分后，只选概率最高的 '+n+' 个。每一行是一名入选专家。',
        String.raw`I=\operatorname{TopK}(\textcolor{cyan}{\operatorname{softmax}(L)})`),
      chapter('读取权重',single?'只选一名专家，并开启归一化。它的合并权重是 1。':normalized?'将入选概率除以它们的和加上稳定小量，得到合并权重。':'本次保留了入选专家的原始概率作为权重。',
        single?String.raw`\textcolor{pink}{w_e}=1`:normalized ? String.raw`\textcolor{pink}{w_e}=p_e/(\sum_{i\in I}p_i+10^{-20})`:String.raw`\textcolor{pink}{w_e}=p_e`),
      chapter('合并结果','每位专家给出一个向量，先乘相应的权重，再把结果加起来。',
        String.raw`\textcolor{gold}{Y}=\sum_{e\in I}\textcolor{pink}{w_e}\,\textcolor{mint}{F_e}`),
    ],
    scene:flow(rows,active,[column('原概率','p','cyan',rows.map(i=>numberOf(r.expert_probs[r.selected_experts[i]])),true),
      column('权重','w','pink',rows.map(i=>w[i])),column('专家值','F','mint',rows.map(i=>x[i]))],['→','×'],
      {labels:rows.map(i=>'专家 '+r.selected_experts[i]),choose:'term',collect:{value:y,operator:'Σ',label:'加权和'}}),
    facts:[{label:'专家编号',value:r.selected_experts[active]},
      {label:'路由分数',value:numberOf(r.expert_logits[r.selected_experts[active]])},
      {label:'入选概率',value:numberOf(r.expert_probs[r.selected_experts[active]]),ink:'cyan'},
      {label:'合并权重',value:w[active],ink:'pink'},{label:'专家输出',value:x[active],ink:'mint'},
      {label:'合并分量 '+p.dim,value:y,ink:'gold',highlight:true}],
    target:{id:op.op_id,coord},termCount:n,note:noteForWindow(rows,n,'名专家')+'专家编号从 0 计。合并时按原句中的位置找回各专家对应的行。'
  };
}

export async function headShape(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const op=lesson.op!,joined=op.op_type==='attn.concat_heads',ref=input(trace,op,'x');
  const width=ref.shape[2], repeat=Number(op.attributes.n_rep ?? 1);
  const h=joined?Math.floor(p.dim/width):Math.floor(p.head/repeat);
  const component=p.dim%width;
  const fixed=joined?[p.token]:[p.head,p.token];
  const [x,y]=await Promise.all([row(ref,[h,p.token],signal),row(output(trace,op),fixed,signal)]);
  const indices=windowAround(width,component);
  const pos=(i:number)=>joined?h*width+i:i;
  return {
    question:joined?'多个头怎样拼成一行？':'多个查询头怎样读取同一组信息？',
    steps:[
      chapter('找到来源',joined?'选第 '+(h+1)+' 个头。每个头在这个词元上给出 '+width+' 个数。':
        '第 '+(p.head+1)+' 个查询头读取第 '+(h+1)+' 组键和值。',String.raw`\textcolor{cyan}{X_{h,t,d}}`),
      chapter('映射位置',joined?'前面每一个头都占用一段连续的分量编号。':'每组键值对应 '+repeat+' 个连续的查询头。',
        joined ? String.raw`c=h\,D_h+d` : String.raw`h=\lfloor q/`+repeat+'\\rfloor'),
      chapter('核对读数','找到新位置后看数值。这里只改变排列或重复使用，没有重新做点积。',
        joined ? String.raw`\textcolor{gold}{Y_{t,c}}=\textcolor{cyan}{X_{h,t,d}}`:String.raw`\textcolor{gold}{Y_{q,t,d}}=\textcolor{cyan}{X_{h,t,d}}`),
    ],
    scene:flow(indices,component,[column('来源','X','cyan',indices.map(i=>x[i])),
      column('目标编号',joined?'c':'q','pink',indices.map(i=>joined?pos(i):p.head)),
      column('读数','Y','gold',indices.map(i=>y[pos(i)]))],['→','→']),
    facts:[{label:joined?'来源头':'键值组',value:'第 '+(h+1)+' 个'},{label:'头内分量',value:component},
      {label:'输入值',value:x[component],ink:'cyan'},{label:'输出值',value:y[p.dim],ink:'gold',highlight:true}],
    target:{id:op.op_id,coord:[...fixed,p.dim]},note:noteForWindow(indices,width)+'公式中的头编号从 0 计。'
  };
}

export async function sampling(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const op=lesson.op!,token=trace.next_token;
  const temperature=peer(trace,op,'sampling.temperature');
  const stochastic=temperature.attributes.do_sample===true;
  const [raw,adjusted,masked,final]=await Promise.all(['raw_probs','repetition_penalty','top_p','final_probs']
    .map(t=>row(output(trace,peer(trace,op,'sampling.'+t)),[],signal)));
  const choice=token.sampled_token_id, ids=[choice];
  const byRank=[...token.top_candidates].sort((a,b)=>b.prob-a.prob);
  for(const t of byRank) if(!ids.includes(t.id)&&ids.length<5)ids.push(t.id);
  let filtered=-1;
  for(let i=0;i<masked.length;i++) if(masked[i]===-Infinity && (filtered===-1||adjusted[i]>adjusted[filtered]))filtered=i;
  if(filtered!==-1&&!ids.includes(filtered)) ids.push(filtered);
  ids.sort((a,b)=>final[b]-final[a]);
  const index=bound(p.term,ids.length), selected=ids[index];
  const label=(id:number)=>id===choice?token.sampled_token_text:byRank.find(t=>t.id===id)?.display??'编号 '+id;
  const ranks=intRange(ids.length);
  return {
    question:'下一个词元是怎样选出来的？',
    steps:[
      chapter('看整张词表','只取最后一个位置，对全部 '+raw.length+' 个词元的分数做归一化，得到原始概率。',String.raw`\textcolor{cyan}{p}=\operatorname{softmax}(z)`),
      chapter('处理候选',stochastic?'按温度和重复惩罚调分，再按本次设置筛选。被过滤的候选分数为 −∞。':
        '贪心模式跳过温度和候选过滤。若设置了重复惩罚，仍会调整分数。',
        stochastic?String.raw`\textcolor{mint}{s'}=\operatorname{Filter}(\textcolor{pink}{s})`:String.raw`\textcolor{mint}{s'}=\textcolor{pink}{s}`),
      chapter('读出选择',stochastic?'按最终概率随机抽取，本次抽到「'+label(choice)+'」。概率最大的一项也未必会被抽中。':
        '选分数最高的词元「'+label(choice)+'」。它的概率不一定等于 100%。',String.raw`\textcolor{gold}{p'}=\operatorname{softmax}(\textcolor{mint}{s'})`),
    ],
    scene:flow(ranks,index,[column('原概率','p','cyan',ids.map(i=>raw[i]),true),
      column('调分后','s','pink',ids.map(i=>adjusted[i])),column('筛选后','s′','mint',ids.map(i=>masked[i])),
      column('最终概率','p′','gold',ids.map(i=>final[i]),true)],['→','→','→'],
      {labels:ids.map(i=>(i===choice?'✓ ':'')+label(i)),choose:'term'}),
    facts:[{label:'查看的候选',value:label(selected)},{label:'原概率',value:raw[selected],ink:'cyan'},
      {label:'筛选后的分数',value:masked[selected],ink:'mint'},{label:'最终概率',value:final[selected],ink:'gold'},
      {label:stochastic?'本次抽到':'最高分',value:label(choice),ink:'gold',highlight:true}],
    note:'仅展示 '+ids.length+' 个候选，概率来自全词表。✓ 标出这条记录实际选中的词元。',
    termCount:ids.length,target:{id:op.op_id,coord:[selected]}
  };
}
