import { extendedApi } from '../../api/extended';
import { api } from '../../api/client';
import type { BackwardTraceSummary } from '../../types/extended';
import { chapter, column, flow, noteForWindow, numberOf, projectionAxes, row, term, windowAround } from './lessonData';
import { addition } from './vectorData';
import type { Lesson, LessonData, MathSource, Selection } from './spatialTypes';

async function predictions(run:BackwardTraceSummary,lesson:Lesson,{token:t}:Selection,signal:AbortSignal):Promise<LessonData>{
  const items=run.per_token_loss;
  const indices=windowAround(items.length,t);
  const labels=indices.map(i=>(i+1)+' · '+run.tokens[i].display);
  const y=items[t].target_token;
  const first=column('正确答案','y','cyan',indices.map(i=>items[i].target_token.display));
  const second=column('目标概率','p','pink',indices.map(i=>items[i].target_prob),true);
  if(lesson.kind==='gradient'){
    const id=lesson.module!.grad_input_tensor_id!;
    const grad=await Promise.all(indices.map(i=>api.value(id,[0,i,items[i].target_token.id])));
    signal.throwIfAborted();
    const values=grad.map(numberOf);
    return {
      question:'目标词的梯度从哪来？',
      steps:[
        chapter('找到目标项','左边是正确答案，右边是模型分给它的概率。这里每一行只看词表中的正确项。',
          String.raw`p_i=\operatorname{softmax}(z_i)_{\textcolor{cyan}{y_i}}`),
        chapter('减去 1','在目标词这一项减去 1。非目标项不减，因而两者收到不同的梯度。',
          String.raw`\textcolor{pink}{p_i}-1`),
        chapter('除以位置数','这次有 '+items.length+' 个预测位置。目标项的梯度为负时，单独提高该分数会局部降低损失。',
          String.raw`\textcolor{gold}{g_{i,y_i}}=(\textcolor{pink}{p_i}-1)/`+items.length),
      ],
      scene:flow(indices,t,[first,second,column('梯度','g','gold',values)],['→','→'],{choose:'token',labels}),
      facts:[{label:'正确答案',value:y.display,ink:'cyan'},{label:'目标概率',value:items[t].target_prob,ink:'pink'},
        {label:'有效位置',value:items.length},{label:'目标项梯度',value:values[indices.indexOf(t)],ink:'gold',highlight:true}],
      note:noteForWindow(indices,items.length,'个位置')+'这里只画交叉熵对目标词分数的梯度。最后一个位置没有下一个词元可对照。'
    };
  }
  return {
    question:'一次预测错得有多远？',
    steps:[
      chapter('对齐下一个词','位置 '+(t+1)+' 的输入是「'+run.tokens[t].display+'」，它要猜的是后面的「'+y.display+'」。',
        String.raw`\textcolor{cyan}{y_i}=x_{i+1}`),
      chapter('计算损失','给正确答案的概率越小，取负对数得到的损失越大。右边的损失取自训练记录。',
        String.raw`\textcolor{mint}{\ell_i}=-\ln \textcolor{pink}{p_i(y_i)}`),
      chapter('求平均','把全部 '+items.length+' 个预测位置的损失相加再除以位置数，得到交叉熵。另有辅助损失时再加到总损失。',
        String.raw`\textcolor{gold}{L_{CE}}=\frac{1}{N}\sum_i\textcolor{mint}{\ell_i}`),
    ],
    scene:flow(indices,t,[first,second,column('位置损失','ℓ','mint',indices.map(i=>items[i].nll_loss))],['→','→'],
      {choose:'token',labels,collect:{value:run.ce_loss,operator:'μ',label:'平均损失'}}),
    facts:[{label:'正确答案',value:y.display,ink:'cyan'},{label:'目标概率',value:items[t].target_prob,ink:'pink'},
      {label:'这个位置的损失',value:items[t].nll_loss,ink:'mint'},{label:'交叉熵',value:run.ce_loss,ink:'gold'},
      {label:'辅助损失',value:run.aux_loss},{label:'总损失',value:run.total_loss,highlight:true,ink:'gold'}],
    note:noteForWindow(indices,items.length,'个位置')+'最后一个位置没有目标词，不参与平均。'
  };
}

export async function trainingData(source:Extract<MathSource,{training:BackwardTraceSummary}>,lesson:Lesson,p:Selection,
    signal:AbortSignal):Promise<LessonData>{
  const {training:run,phase}=source;
  if(lesson.kind==='loss'||lesson.kind==='gradient') return predictions(run,lesson,p,signal);
  const d=p.dim;
  if(lesson.residual){
    const [before,delta,out]=await Promise.all(lesson.residual.map(id=>row(run.tensors[id],[0,p.token],signal)));
    return addition(before,delta,out,d,lesson.module!.block==='self_attn');
  }
  if(lesson.kind==='update'){
    const param=run.adamw_params.find(v=>v.param_name===source.parameter)!;
    const fixed=param.shape.length===1 ? [] : [p.row];
    const [w,g,delta,next]=await Promise.all([param.w_old_tensor_id,param.grad_tensor_id,param.delta_w_tensor_id,param.w_new_tensor_id]
      .map(id=>row(run.tensors[id],fixed,signal)));
    const cell=await extendedApi.adamwCell(run.backward_id,param.param_name,[...fixed,d]);
    signal.throwIfAborted();
    const indices=windowAround(w.length,d), get=(a:Float32Array)=>indices.map(i=>a[i]);
    return {
      question:'同一格权重怎样更新？',
      steps:[
        chapter('读梯度','本次更新使用裁剪后的梯度。AdamW 分别记录梯度的一阶和二阶动量。',
          String.raw`\textcolor{cyan}{g}\longrightarrow m,\ v`),
        chapter('算改变量','校正两种动量，再结合学习率和权重衰减，得到这一次的改变量。',
          String.raw`\textcolor{mint}{\Delta w}=-\eta\left(\frac{\hat m}{\sqrt{\hat v}+\varepsilon}+\lambda w\right)`),
        chapter('加回旧值','旧权重加上本次的实际改变量，得到新权重。公式演示只读取已经完成的这一步。',
          String.raw`\textcolor{gold}{w'}=\textcolor{pink}{w}+\textcolor{mint}{\Delta w}`),
      ],
      scene:flow(indices,d,[column('梯度','g','cyan',get(g)),column('旧权重','w','pink',get(w)),
        column('改变量','Δw','mint',get(delta)),column('新权重','w′','gold',get(next))],['','+','='],{choose:'dim'}),
      facts:[{label:'裁剪后梯度',value:g[d],ink:'cyan'},{label:'旧权重',value:w[d],ink:'pink'},{label:'一阶动量',value:cell.m},
        {label:'二阶动量',value:cell.v},{label:'实际改变量',value:delta[d],ink:'mint'},
        {label:'新权重',value:next[d],ink:'gold',highlight:true}],
      precision:[{label:'自适应步长项',value:cell.adam_step_term},{label:'衰减项',value:cell.weight_decay_term},{label:'学习率',value:cell.lr}],
      note:noteForWindow(indices,w.length)+'这一格的原始坐标为 ['+[...fixed,d].join(', ')+']。'
    };
  }
  const op=lesson.module!,t=p.token,reverse=phase==='backward';
  const ref=run.tensors[(reverse?op.grad_output_tensor_id:op.forward_output_tensor_id)!];
  const otherId=reverse?op.grad_input_tensor_id:op.forward_input_tensor_id;
  const other=otherId && run.tensors[otherId];
  const out=await row(ref,[0,t],signal);
  const idx=projectionAxes(out.length,d);
  const vals=idx.map(i=>out[i]);
  if(op.block==='embed_tokens'){
    const token=run.tokens[t];
    return {
      question:reverse?'梯度流到哪一行？':'这个词元怎样进入模型？',
      steps:[
        chapter('定位词元','第 '+(t+1)+' 个位置是「'+token.display+'」。',String.raw`i_t=\textcolor{cyan}{`+token.id+'}'),
        chapter('找到表行',reverse?'同一编号出现多次时，各位置的梯度会贡献给同一行。':'词元编号就是嵌入表的行编号。',
          String.raw`\textcolor{pink}{E}[i_t,:]`),
        chapter(reverse?'看梯度':'读向量',reverse?'箭头是这个位置对嵌入表的梯度贡献。共享权重还可能收到词表投影传来的梯度。':'箭头表示从表中取出的初始向量。',
          reverse?String.raw`g_{E[i_t,:]}\mathrel{+}=\textcolor{gold}{g_t}`:String.raw`\textcolor{gold}{x_t}=E[i_t,:]`),
      ],
      scene:{kind:'vectors',mode:'lookup',terms:[],axes:idx.map(String),result:term(reverse?'梯度':'输出',reverse?'g':'x','gold',vals),
        lookup:{id:token.id,text:token.display,position:t}},
      facts:[{label:'词元',value:token.display,ink:'cyan'},{label:'编号',value:token.id,ink:'pink'},
        {label:reverse?'梯度':'输出',value:out[d],ink:'gold',highlight:true}],
      note:'数据来自本次训练记录的词嵌入模块。'
    };
  }
  if(!other)throw new Error('这份训练记录没有保留模块两端的读数。');
  const before=await row(other,[0,t],signal);
  const left=reverse?out:before,right=reverse?before:out;
  const common=left.length===right.length;
  const indices=windowAround(out.length,d,5);
  const entries=(arr:Float32Array)=>indices.map(i=>i<arr.length?arr[i]:'—');
  const symbol=({self_attn:'Attn',mlp:'MLP',lm_head:'Linear'} as Record<string,string>)[op.block] ?? 'RMSNorm';
  return {
    question:reverse?'梯度怎样穿过这个模块？':'模块输入和输出有何不同？',
    steps:[
      chapter(reverse?'输出梯度':'读取输入',reverse?'后面的模块先传来输出端梯度。它表示损失对各输出分量的敏感程度。':'先固定词元，查看这个模块收到的向量。',
        reverse?String.raw`\textcolor{cyan}{g_Y}=\partial L/\partial Y`:String.raw`\textcolor{cyan}{X_t}\in\mathbb{R}^{`+left.length+'}'),
      chapter(reverse?'沿模块回传':'经过模块',reverse?'反向传播按链式法则把各项影响传回输入端。J 表示输出对输入的导数矩阵。':'模块读取所需的输入，再算出新的向量。图中省略内部运算。',
        reverse ? String.raw`J=\partial Y/\partial X` : '\\operatorname{'+symbol+'}(\\textcolor{cyan}{X})'),
      chapter(reverse?'输入梯度':'读取输出',reverse?op.zh_explain:'注意输出有 '+right.length+' 个分量。读数来自这个模块的输出端。',
        reverse?(op.block==='mlp'&&run.aux_loss!==0 ? String.raw`\textcolor{gold}{g_X}=J^\top g_Y+\nabla_X L_{aux}` : String.raw`\textcolor{gold}{g_X}=J^\top\textcolor{cyan}{g_Y}`)
          :'\\textcolor{gold}{Y}=\\operatorname{'+symbol+'}(\\textcolor{cyan}{X})'),
    ],
    scene:flow(indices,d,[column(reverse?'输出梯度':'输入',reverse?'gᵧ':'X','cyan',entries(left)),
      column(reverse?'输入梯度':'输出',reverse?'gₓ':'Y','gold',entries(right))],['→'],{choose:'dim',transform:reverse?'Jᵀ':symbol}),
    facts:[{label:'模块',value:op.name.split(' (')[0]},{label:'输入宽度',value:before.length},{label:'输出宽度',value:out.length},
      {label:reverse?'输出端梯度':'输入值',value:left[d]??'无对应列',ink:'cyan'},
      {label:reverse?'输入端梯度':'输出值',value:right[d]??'无对应列',ink:'gold',highlight:true}],
    note:noteForWindow(indices,out.length)+'按模块记录。同编号仅便于对照，每个输出可以依赖多个输入。'+(common?'':'宽度不同的一侧以横线表示没有该列。')
  };
}
