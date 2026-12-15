import type { TraceSummary } from '../../types/api';
import { output } from './lessons';
import { chapter, input, numberOf, projectionAxes, provenance, row, short, term } from './lessonData';
import type { Lesson, LessonData, Selection } from './spatialTypes';

export async function vectors(trace:TraceSummary,lesson:Lesson,p:Selection,signal:AbortSignal):Promise<LessonData> {
  const {head:h,token:t,dim:d}=p,op=lesson.op!;
  const axes=projectionAxes(lesson.width!,d);
  const fixed=lesson.heads ? [h,t] : [t];
  const target={id:op.op_id,coord:[...fixed,d]};
  const out=await row(output(trace,op),fixed,signal);
  const selected=(r:Float32Array)=>axes.map(i=>r[i]);
  if(lesson.kind==='embedding'){
    const entry=await provenance(trace,op,[t,d],'lookup',signal);
    const table=trace.tensors[op.params.find(b=>b.slot==='weight')!.tensor_id];
    const weight=await row(table,[entry.weight_row_index],signal);
    const result=term('初始向量','x','gold',selected(out));
    return {target,
      question:'「'+entry.token_text+'」怎样变成向量？',
      steps:[
        chapter('找到编号','先把文字切成词元。这是第 '+(t+1)+' 个，词表编号为 '+entry.token_id+'。',String.raw`\mathrm{ID}(t)=\textcolor{cyan}{`+entry.token_id+'}'),
        chapter('找到整行','用编号去嵌入表里找对应的行。相同编号总会取到同一行。',String.raw`\textcolor{pink}{E}[\textcolor{cyan}{`+entry.weight_row_index+'},:]'),
        chapter('取出向量','取出的 '+out.length+' 个数一起代表这个词元。改变所选分量，可以看同一个向量的其他坐标。',
          String.raw`\textcolor{gold}{x_t}=\textcolor{pink}{E}[\mathrm{ID}(t),:]`),
      ],
      scene:{kind:'vectors',mode:'lookup',terms:[],axes:axes.map(String),result,lookup:{id:entry.token_id,text:entry.token_text,position:t}},
      facts:[{label:'词元',value:entry.token_text,ink:'cyan'},{label:'词表编号',value:entry.token_id,ink:'cyan'},
        {label:'嵌入表形状',value:table.shape.join(' × ')},
        {label:'表中这一格',value:weight[d],ink:'pink'},{label:'输出分量 '+d,value:out[d],ink:'gold',highlight:true}],
      note:'句中位置和词表编号是两回事。在后面的注意力里，同一个词元也能读到不同的前文。'
    };
  }
  if(lesson.kind==='residual'){
    const [before,delta]=await Promise.all(['lhs','rhs'].map(slot=>row(input(trace,op,slot),[t],signal)));
    return {...addition(before,delta,out,d,op.op_type==='residual.add_attn'),target};
  }
  if(lesson.kind==='rotation'){
    const r=await provenance(trace,op,target.coord,'rope',signal);
    const angle=numberOf(r.angle);
    const base=term('旋转前','x','cyan',[numberOf(r.x_a),numberOf(r.x_b)]);
    const result=term('旋转后','x′','gold',[out[r.dim_a],out[r.dim_b]]);
    return {target,
      question:'同一对数字怎样带上位置信息？',
      steps:[
        chapter('选两个分量','取前、后半段中配对的分量 '+r.dim_a+' 和 '+r.dim_b+'。它们就是这支箭头在平面上的两个坐标。',
          String.raw`\textcolor{cyan}{(u,v)}=(x_{`+r.dim_a+'},x_{'+r.dim_b+'})'),
        chapter('按位置旋转','位置编号从 0 开始。这个位置的转角为 '+short(angle)+' 弧度。'+(angle===0?'换到第二个词元观察转动。':'弧线表示旋转方向。'),
          String.raw`\textcolor{pink}{\alpha}=t\,\omega_d`),
        chapter('读出新坐标','C 和 S 是这条记录里的余弦和正弦系数。旋转把一对数变成新的一对数。',
          String.raw`\textcolor{gold}{(u',v')}=(uC-vS,\ uS+vC)`),
      ],
      scene:{kind:'vectors',mode:'rotate',axes:[r.dim_a,r.dim_b].map(String),terms:[base],result,angle},
      facts:[{label:'位置编号 t',value:t},{label:'角频率 ω',value:numberOf(r.theta)},
        {label:'转角（弧度）',value:angle,ink:'pink'},{label:'余弦系数 C',value:numberOf(r.cos)},{label:'正弦系数 S',value:numberOf(r.sin)},
        {label:'原分量 '+d,value:numberOf(d===r.dim_a?r.x_a:r.x_b),ink:'cyan'},
        {label:'旋转后分量 '+d,value:out[d],ink:'gold',highlight:true}],
      note:'旋转位置编码 (RoPE) 作用于查询和键。试着换词元，或选择另一对分量。'
    };
  }
  const data=await Promise.all(axes.map(i=>provenance(trace,op,[...fixed,i],'rmsnorm',signal)));
  const r=data[0];
  const base=term('输入','x','cyan',data.map(i=>numberOf(i.x_val)));
  const intermediate=term('统一缩放','u','pink',data.map(i=>numberOf(i.x_norm)));
  const result=term('输出','y','gold',selected(out));
  return {target,
    question:'一行数字怎样调整尺度？',
    steps:[
      chapter('整行求尺度','先把这行 '+out.length+' 个数分别平方，再求平均值。加上一个小量，避免除以 0。',
        String.raw`m=\frac{1}{D}\sum_d\textcolor{cyan}{x_d}^2`),
      chapter('统一缩放','开方后取倒数，整行都乘这个系数。箭头保持方向，长度随它变化。',
        String.raw`\textcolor{pink}{u}=\frac{\textcolor{cyan}{x}}{\sqrt{m+\varepsilon}}`),
      chapter('逐项缩放','每一项再乘对应的可学习权重 γ。'+(r.gamma===1?'这里 γ 为 1，所以选中的这一项不变。':'不同分量可以有不同的缩放幅度。'),
        String.raw`\textcolor{gold}{y_d}=\gamma_d\,\textcolor{pink}{u_d}`),
    ],
    scene:{kind:'vectors',mode:'normalize',terms:[base],axes:axes.map(String),intermediate,result},
    facts:[{label:'原始分量',value:numberOf(r.x_val),ink:'cyan'},{label:'整行平方均值',value:numberOf(r.mean_sq)},
      {label:'小量 ε',value:r.eps},{label:'共用的倒数',value:numberOf(r.rsqrt)},
      {label:'缩放后的分量',value:numberOf(r.x_norm),ink:'pink'},{label:'权重 γ',value:numberOf(r.gamma)},
      {label:'输出分量 '+d,value:out[d],ink:'gold',highlight:true}],
    note:'这种归一化叫 RMSNorm。换一个分量，共用的倒数仍然相同。'
  };
}

export function addition(before:Float32Array,delta:Float32Array,out:Float32Array,d:number,attn:boolean):LessonData{
  const axes=projectionAxes(out.length,d);
  const selected=(r:Float32Array)=>axes.map(i=>r[i]);
  const base=term(attn?'层输入':'中间值',attn?'H':'R','cyan',selected(before));
  const update=term(attn?'注意力更新':'前馈更新',attn?'Y':'F','pink',selected(delta));
  const result=term(attn?'中间值':'层输出',attn?'R':'H′','gold',selected(out));
  return {
    question:attn?'注意力为原向量加了什么？':'前馈怎样改变这一层的输出？',
    steps:[
      chapter('保留原向量','蓝色箭头保留'+base.name+'。它沿着旁路到达加法节点，原有信息可以直接传到下一步。',
        '\\textcolor{cyan}{'+base.symbol+'}'),
      chapter('接上更新','把粉色的'+update.name+'平移到蓝色箭头的终点。它的方向和长度都不变。',
        '\\textcolor{cyan}{'+base.symbol+'}+\\textcolor{pink}{'+update.symbol+'}'),
      chapter('读出结果','从原点指向新终点，就是两支箭头的和。'+(attn?'中间值还要经过前馈分支。':'这个结果离开当前层。'),
        '\\textcolor{gold}{'+result.symbol+'}=\\textcolor{cyan}{'+base.symbol+'}+\\textcolor{pink}{'+update.symbol+'}'),
    ],
    scene:{kind:'vectors',mode:'add',terms:[base,update],axes:axes.map(String),result},
    facts:[{label:base.name,value:before[d],ink:'cyan'},{label:'＋ '+update.name,value:delta[d],ink:'pink'},
      {label:result.name,value:out[d],ink:'gold',highlight:true}],
    note:'这里的加法叫残差连接 (Residual)。两个向量的同编号分量相加，输出仍有 '+out.length+' 个分量。'
  };
}
