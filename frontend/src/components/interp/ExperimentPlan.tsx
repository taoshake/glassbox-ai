import { ArrowRight, ArrowDownUp, Blocks, ChartNoAxesCombined, Files, Focus, Layers3, ListOrdered, MousePointer2, ScanLine, SlidersHorizontal, TextCursorInput, Waypoints } from 'lucide-react';
import styles from './Interp.module.css';

const plans = {
  lens: {
    question:'模型从哪一层开始改变答案？',
    steps:[
      [TextCursorInput,'固定输入','输入一句话，再运行逐层解码。勾选「包含层内子阶段」可以分别观察注意力和前馈。'],
      [Layers3,'逐层比较','沿着最右一列往下看。每格都是模型停在这个阶段时，对下一个词元的预测。'],
      [MousePointer2,'点一个格子','查看候选排名和目标概率曲线，找出首选词发生变化的位置。'],
    ],
  },
  dla: {
    question:'哪一部分把目标词的分数推高了？',
    steps:[
      [Focus,'选一个目标','第一次可保留 −1 并留空目标词元编号，使用末位置的首选词。'],
      [Blocks,'拆开原始分数','运行直接归因，比较词嵌入、各注意力头和前馈分支的贡献。'],
      [ArrowDownUp,'区分正负','正值推高分数，负值拉低分数。这些贡献相加，能否还原这个词的原始分数？'],
    ],
  },
  patch: {
    question:'换回一个部件的结果，预测会变吗？',
    steps:[
      [Files,'准备两句话','先试「我爱数学」与「我爱音乐」。两句话分词后的长度需要相同。'],
      [Waypoints,'换回一处结果','执行修补，把原句某一处的中间结果放进对照句，再做一次预测。'],
      [ScanLine,'对照差距','观察哪些位置能让目标分数更接近原句，再尝试另一组输入。'],
    ],
  },
  precision: {
    question:'计算精度变低，预测也会变吗？',
    steps:[
      [SlidersHorizontal,'选择精度','选一种或多种精度，运行对照。每次都用相同文本，并以 FP32 作为参照。'],
      [ListOrdered,'看候选排名','先看最可能接的词是否改变，再比较其他候选的概率。'],
      [ChartNoAxesCombined,'追踪误差','沿各层查看误差，观察哪一步的差异明显增大。'],
    ],
  },
} as const;

export function ExperimentPlan({kind,id}:{kind:keyof typeof plans;id?:string}){
  const plan=plans[kind];
  return <section className={styles.plan} id={id} aria-label="实验步骤">
    <h3>{plan.question}</h3>
    <ol>{plan.steps.map(([Icon,label,detail],i)=><li key={label}>
      <div><span><Icon size={22}/></span>{i<2&&<i><ArrowRight size={17}/></i>}</div>
      <strong>{label}</strong><p>{detail}</p>
    </li>)}</ol>
  </section>;
}
