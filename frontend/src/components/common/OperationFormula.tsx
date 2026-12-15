import type { OpRecord, TraceSummary } from '../../types/api';
import { KatexFormula } from './KatexFormula';
import styles from './OperationFormula.module.css';

const meanings: Record<string,string> = {
  embed_lookup:'t 是句中位置，iₜ 是这个位置的编号。到表 E 的对应行，读取第 d 个分量。',
  'rmsnorm.pow2':'x 是输入行，d 是选中的分量。只把这个数和自己相乘。',
  'rmsnorm.mean':'Σ 表示相加。把一行中全部 D 个平方值加起来，再除以 D。',
  'rmsnorm.rsqrt':'m 是平方均值，ε 是加在根号内的稳定常数。r 将被同一行的所有分量共用。',
  'rmsnorm.normalize':'x 取自平方前的输入，r 取自上一步。每个位置都使用自己那一行的 r。',
  'rmsnorm.scale':'γ 是可学习的缩放权重。固定列 d，各位置都用同一个 γ 分量。',
  'attn.q_norm':'Q 是一个头的一行查询。只沿头内分量求均值，γ 是查询分支的缩放权重。',
  'attn.k_norm':'K 是一个头的一行键。只沿头内分量求均值，γ 是键分支的缩放权重。',
  'attn.rope_freqs':'位置 t 从 0 开始，ω 是第 j 对分量的频率，a 是振幅。切换两个输出查看余弦 C 和正弦 S。',
  'attn.rope_q':'把前后半段的对应分量配成 (u, v)。rotateHalf 将其变成 (−v, u)，再用余弦 C 和正弦 S 逐项组合。',
  'attn.rope_k':'键也按两半配对。⊙ 是逐项乘法，同一位置的查询和键使用相同的余弦与正弦。',
  'attn.qk_matmul':'固定头 h 和行 i，列 j 决定取哪一个键。Σ 表示把头内每对分量的乘积加起来。',
  'attn.qk_scale':'S 是原始点积分数。Dₕ 是一个头的宽度，所有格子共用同一个除数。',
  'attn.causal_mask':'行 i 提出查询，列 j 提供线索。j 大于 i 时，列在行的右边，标为 −∞。',
  'attn.softmax_max':'固定行 i，在全部列 j 中找最大值。每行只产生一个 m，下一步同一行都减它。',
  'attn.softmax_exp':'exp 表示取自然指数。行内最高分减去自己得到 0，指数为 1。被遮住的位置得到 0。',
  'attn.softmax_prob':'分子是当前格的指数值，分母是同一行所有指数值的和。P 表示一个头在这行分给各来源的份额。',
  'attn.pv_matmul':'P 的第 i 行给出各个位置的份额，V 的第 d 列给出相应的数。对来源位置 j 逐项乘、再相加。',
  'attn.concat_heads':'h 和 d 从 0 起算。把头编号乘以头宽 Dₕ，再加头内分量编号 d，就得到拼接后的列号。',
  'residual.add_attn':'H 是进入本层的向量，Y 是所有头合并并投影后的更新。两边取相同的行和列。',
  'residual.add_mlp':'H′ 是第一次相加的结果，F 是该位置的前馈更新。H″ 将进入下一层或最终归一化。',
  'ffn.sigmoid':'G 是门控分数。指数里的负号很重要，分数越大，开度 s 越接近 1。',
  'ffn.silu':'σ(G) 是上一步的开度。用它乘回原分数 G，得到门控激活 A。这个结果可以是负数。',
  'ffn.swiglu_mul':'A 是门控激活，U 是上投影。⊙ 只把两个矩阵的同一格相乘，这里不用求和。',
  'moe.router_softmax':'e 指一个候选专家，j 遍历全部专家。只在同一词元内部把路由得分 L 换成概率。',
  'moe.topk_select':'K 是每个词元调用的专家数，I 保存专家编号。切换两个输出，相同入选序号的 w 是该专家的合并权重。',
  'moe.weighted_combine':'位置 t 的入选集合是 Iₜ。按原句位置找到各个专家的结果，第 d 个数分别乘权重 w 后相加。',
  'sampling.raw_probs':'T 是输入长度。行号从 0 开始，T−1 取最后一行。Softmax 把这一行的全部分数换成概率。',
  'sampling.temperature':'x 和 y 分别是调整前后的分数，τ 是温度。τ 大于 1 时分差缩小，小于 1 时分差增大。',
  'sampling.repetition_penalty':'I 是输入里已经出现的编号。r 是惩罚系数，正分除以 r，非正分乘 r，其余分数不变。',
  'sampling.top_k':'x 是当前分数，括号内的 K 是按分数从高到低的名次。和第 K 名并列的候选也会保留。',
  'sampling.top_p':'先按当前分数排序。第 j 名能否留下，取决于排在它前面的候选累计概率是否已经超过阈值。',
  'sampling.final_probs':'x 是处理后的候选分数，p 是最终概率，c 是这次选中的词元编号。',
};

const projectionInputs: Record<string,string> = {
  'attn.q_proj':'查询', 'attn.k_proj':'键', 'attn.v_proj':'值', 'attn.o_proj':'多头输出',
  'ffn.gate_proj':'门控', 'ffn.up_proj':'上投影', 'ffn.down_proj':'下投影',
  'moe.router_logits':'专家路由', 'lm_head.proj':'词表',
};

export function operationReading(op:OpRecord, trace:TraceSummary) {
  const kind=op.op_type.replace(/^moe\.expert\./,'ffn.');
  const source=trace.tensors[op.inputs[0]?.tensor_id];
  const weight=trace.tensors[op.params[0]?.tensor_id];
  if (op.formula_latex==='y=x') return 'x 是输入分数，y 是输出分数。这次设置让分数原样通过。';
  if (projectionInputs[kind]) {
    const width=weight?.shape.at(-1) ?? source?.shape.at(-1);
    return '右上角的 ⊤ 表示转置。取输入的一行与'+projectionInputs[kind]+'权重的一行，把'+
      (width ? width+' 对分量' : '对应分量')+'分别相乘，再相加。';
  }
  if (kind==='attn.gqa_repeat_k' || kind==='attn.gqa_repeat_v') {
    const repeats = op.attributes.n_rep;
    return repeats===1 ? '本次每个查询头都有对应的键值头，前后头数相同。' :
      'h 是从 0 起算的查询头索引。每组有 '+String(repeats ?? 'r')+' 个查询头，共用一个键值头。把 h 除以组大小并向下取整，就能找到原头。';
  }
  const explanation = meanings[kind] ?? op.zh_explain;
  if (kind==='attn.qk_scale' && typeof op.attributes.divisor==='number') {
    return explanation+' 本次除数约为 '+Number(op.attributes.divisor.toPrecision(6))+'。';
  }
  return explanation;
}

/** Render the expression attached to this execution, including bypassed filters. */
export function OperationFormula({op,trace}:{op:OpRecord;trace:TraceSummary}) {
  return <div className={styles.formula} data-formula-op={op.op_type}>
    {op.attributes.surgery_modified ? <span>本次输出经过干预。下式描述干预前的计算规则。</span> : null}
    {op.formula_latex && <KatexFormula latex={op.formula_latex}/>}
    <div>{operationReading(op,trace)}</div>
  </div>;
}
