import type { TraceSummary } from '../../types/api';
import { readFullKeyRow, summarizeAttentionRow } from '../micro/replay/replayScenes';
import { bound, output } from './lessons';
import { chapter, column, flow, noteForWindow, numberOf, peer, point, projectionAxes, provenance, row,
  short, term, tokenName, windowAround } from './lessonData';
import { series, type Lesson, type LessonData, type Selection } from './spatialTypes';

export async function dotProduct(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const op=lesson.op!,match=lesson.kind==='match';
  const position=Array.isArray(op.attributes.routed_tokens) ? op.attributes.routed_tokens.indexOf(p.token) : p.token;
  const coord=match?[p.head,position,p.key]:[position,lesson.candidate?p.row:p.dim];
  const result=await provenance(trace,op,coord,'matmul',signal);
  const {a_values:a,b_values:b,products,cumsum,k_len:n}=result;
  if(!n || [a,b,products,cumsum].some(c=>c.length!==n))throw new Error('点积的参与项数不完整。');
  const k=bound(p.term,n), indices=windowAround(n,k,8);
  const answer=numberOf(result.output_value);
  const target=trace.next_token.top_candidates.find(item=>item.id===p.row) ?? (trace.next_token.id===p.row?trace.next_token:undefined);
  const label=lesson.candidate ? '候选'+(target?'「'+target.display+'」':'编号 '+p.row) : '输出分量 '+p.dim;
  const left=match?'查询':'输入',right=match?'键':'权重';
  const x=match?'Q':'x', y=match?'K':'W', z=match?'S':'y';
  const first=String.raw`\textcolor{cyan}{`+x+String.raw`}\cdot\textcolor{pink}{`+y+'}';
  const mult=String.raw`\textcolor{cyan}{`+x+String.raw`_{d}}\times\textcolor{pink}{`+y+String.raw`_{d}}=\textcolor{mint}{u_d}`;
  return {
    question:match?'「'+trace.tokens[p.token].display+'」与「'+trace.tokens[p.key].display+'」怎么打分？':label+'是怎么算的？',
    steps:[
      chapter('取两行',match?'取当前词元的查询和来源词元的键。两个向量各有 '+n+' 个数。'
        :'取这个位置的输入行和对应的权重行，二者各有 '+n+' 个数。',first),
      chapter('逐对相乘','同编号的两个数相乘。同号时乘积为正，异号时为负。选左图中任意一行查看这一项。',mult),
      chapter('全部求和','把全部 '+n+' 个乘积相加。'+(match?'分数越高，在同一行未被遮住的位置中分到的注意力越多。':'这就是所选输出的一格。'),
        '\\textcolor{gold}{'+z+'}=\\sum_{d=0}^{'+(n-1)+'}\\textcolor{mint}{u_d}'),
    ],
    scene:flow(indices,k,[
      column(left,x,'cyan',indices.map(i=>numberOf(a[i]))),
      column(right,y,'pink',indices.map(i=>numberOf(b[i]))),
      column('乘积','u','mint',indices.map(i=>numberOf(products[i]))),
    ],['×','≈'],{choose:'term',collect:{label:match?'点积分数':'输出',operator:'Σ',value:answer,cumulative:indices.map(i=>numberOf(cumsum[i]))}}),
    facts:[
      {label:left+'分量 '+k,value:numberOf(a[k]),ink:'cyan'},
      {label:'× '+right+'分量 '+k,value:numberOf(b[k]),ink:'pink'},
      {label:'这一项的乘积',value:numberOf(products[k]),ink:'mint'},
      {label:'前 '+(k+1)+' 项累加',value:numberOf(cumsum[k])},
      {label:match?'记录的分数':'记录的输出',value:answer,ink:'gold',highlight:true}],
    precision:[{label:'全量逐项重算',value:numberOf(result.reconstructed_sum)},{label:'绝对误差',value:result.numerical_error??'不适用'}],
    target:{id:op.op_id,coord},termCount:n,
    note:noteForWindow(indices,n)+(lesson.candidate?'词元编号 '+p.row+'。':'')+'Σ 表示将所有项相加。'
  };
}

export async function attention(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const op=lesson.op!, {token:q,key:k,head:h}=p, n=trace.tokens.length;
  const [score,scale,mask,exp,prob]=await Promise.all(['qk_matmul','qk_scale','causal_mask','softmax_exp','softmax_prob']
    .map(t=>readFullKeyRow(output(trace,peer(trace,op,'attn.'+t)),h,q,signal)));
  const peak=(await row(output(trace,peer(trace,op,'attn.softmax_max')),[h,q],signal))[0];
  const summary=summarizeAttentionRow(prob);
  if([score,scale,mask,exp,prob].some(r=>r.length!==n))throw new Error('这一行与词元数不同。');
  const divisor=Number(peer(trace,op,'attn.qk_scale').attributes.divisor);
  const indices=windowAround(n,k), hidden=mask[k]===-Infinity;
  const words=indices.map(i=>tokenName(trace,i));
  return {
    question:'「'+trace.tokens[q].display+'」能从哪些位置获取信息？',
    steps:[
      chapter('缩放打分','同一行里的每个打分都除以 '+short(divisor)+'。这让大分数对概率的影响更温和。',
        String.raw`\textcolor{cyan}{s_j}=Q_i\cdot K_j/\sqrt{D_h}`),
      chapter('遮住未来',n===1?'句子只有一个位置，没有未来词元要遮住。':q===n-1?'已在最后一个位置。换到句子中间，看哪些分数变成 −∞。':
        '第 '+(q+1)+' 个词元只能看自己和前面的位置。未来分数变成 −∞，取指数后就是 0。',
        String.raw`\textcolor{pink}{m_j}=\begin{cases}s_j&j\le i\\-\infty&j>i\end{cases}`),
      chapter('分配份额','每项减去同一个行最大值再取指数，除以整行指数之和。'+(hidden?'你选的位置已被遮住，所以权重为 0。':'圆点面积表示权重。'),
        String.raw`\textcolor{gold}{P_{ij}}=\frac{\textcolor{mint}{e^{m_j-\max(m)}}}{\sum_k e^{m_k-\max(m)}}`),
    ],
    scene:flow(indices,k,[
      column('已缩放','s','cyan',indices.map(i=>scale[i])),
      column('遮罩后','m','pink',indices.map(i=>mask[i])),
      column('取指数','eˣ','mint',indices.map(i=>exp[i])),
      column('注意力','P','gold',indices.map(i=>prob[i]),true),
    ],['→','→','→'],{labels:words,choose:'key'}),
    facts:[
      {label:'点积分数',value:score[k]},
      {label:'除以 '+short(divisor),value:scale[k],ink:'cyan'},
      {label:hidden?'未来位置':'保留分数',value:mask[k],ink:'pink'},
      {label:'本行最大值',value:peak},
      {label:'平移后取指数',value:exp[k],ink:'mint'},
      {label:'该位置权重',value:prob[k],ink:'gold',highlight:true},
      {label:'全部 '+n+' 项权重和',value:summary.sum}],
    target:{id:op.op_id,coord:[h,q,k]},note:noteForWindow(indices,n)+'选一行，再去「加权汇集信息」看这个份额怎么用。'
  };
}

export async function weighted(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const op=lesson.op!, {head:h,token:q,key:k,dim:d}=p;
  const axes=projectionAxes(lesson.width!,d);
  const entries=await Promise.all(axes.map(dim=>provenance(trace,op,[h,q,dim],'matmul',signal)));
  const r=entries[0], n=trace.tokens.length;
  if(entries.some(e=>e.k_len!==n||e.cumsum.length!==n))throw new Error('词元与贡献项没有对齐。');
  const indices=windowAround(n,k,series.length);
  const terms=indices.map(i=>({
    ...term(trace.tokens[i].display,'V'+(i+1),series[i%series.length],entries.map(e=>numberOf(e.b_values[i]))),
    factor:numberOf(r.a_values[i]), key:i,
    product:point(entries.map(e=>numberOf(e.products[i]))),
    start:point(entries.map(e=>i?numberOf(e.cumsum[i-1]):0)),
  }));
  const result=term('头输出','O','gold',entries.map(e=>numberOf(e.output_value)));
  const coef=numberOf(r.a_values[k]);
  return {
    question:'「'+trace.tokens[q].display+'」怎样汇集前文？',
    steps:[
      chapter('取值向量','每个词元都准备了一支值向量 V。箭头的方向和长度取自同一个头，颜色用来区分位置。',
        String.raw`\textcolor{cyan}{V_1},\,\ldots,\,\textcolor{pink}{V_T}`),
      chapter('乘上权重',coef===0?'选中位置的权重为 0，它的箭头缩到原点。':coef===1?'这个位置分到了全部权重，箭头长度保持不变。':
        '每支箭头只保留分给它的份额。「'+trace.tokens[k].display+'」保留原长度的 '+short(coef*100,4)+'%。',
        String.raw`\textcolor{mint}{C_j}=\textcolor{lilac}{P_{ij}}\,\textcolor{cyan}{V_j}`),
      chapter('首尾相加','平移每支箭头，让它的尾部接在上一支的尖端。金色箭头从原点指向最终位置，表示这个头的输出。',
        String.raw`\textcolor{gold}{O_i}=\sum_{j=1}^{T}\textcolor{lilac}{P_{ij}}\,\textcolor{cyan}{V_j}`),
    ],
    scene:{kind:'vectors',mode:'weight',axes:axes.map(String),terms,result,active:k},
    facts:[
      ...terms.map(t=>({label:tokenName(trace,t.key)+' 的权重',value:t.factor,ink:t.ink,choose:{axis:'key' as const,index:t.key}})),
      {label:'选中的值 V',value:numberOf(r.b_values[k]),ink:series[k%series.length]},
      {label:'权重 × 值',value:numberOf(r.products[k]),ink:'mint'},
      {label:'全部 '+n+' 项相加',value:result.value[0],ink:'gold',highlight:true}],
    precision:[{label:'累加至本项',value:numberOf(r.cumsum[k])},{label:'逐项重算',value:numberOf(r.reconstructed_sum)},
      {label:'与记录相差',value:r.numerical_error??'不适用'}],
    target:{id:op.op_id,coord:[h,q,d]},
    note:noteForWindow(indices,n,'个词元')+(indices.length<n?'首尾位置按全行累计，金色包含全部词元。':'权重为 0 的箭头不改变终点。')+'这里还没有合并其他头。'
  };
}
