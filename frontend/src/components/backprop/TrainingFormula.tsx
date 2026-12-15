import type { BackwardOpRecord, BackwardTraceSummary } from '../../types/extended';
import { KatexFormula } from '../common/KatexFormula';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import styles from './TrainingFormula.module.css';

const tex = String.raw;
const norm = {
  formula: tex`y_i=\gamma_i\,x_i\bigg/\sqrt{\frac1D\sum_{j=1}^D x_j^2+\varepsilon}`,
  note: '一行有 D 个数。先算这一行的平方均值，再加上防止除零的小量 ε。每个分量除以同一个平方根，最后乘上各自的可学习系数 γ。',
};
const forwardRules: Record<string,{formula:string;note:string}> = {
  embed_tokens: {
    formula: tex`x_t=E_{i_t,:}`,
    note: 't 是词元的位置，iₜ 是词元编号。先在输入端找编号，再到输出端看从嵌入表 E 取出的整行数字。',
  },
  input_ln: norm, post_ln: norm, final_norm: norm,
  self_attn: {
    formula: tex`P=\operatorname{softmax}_{\rm row}\left(\frac{QK^\top}{\sqrt{d_h}}+M\right)`,
    note: '每个头把处理过位置的查询 Q 与键 K 做点积。除以头内维数 dₕ 的平方根后，掩码 M 遮住未来位置。每行转成份额 P，再按份额汇总值 V。多个头的结果拼接、投影后得到输出。训练时还会按配置随机丢弃部分信号。',
  },
  mlp: {
    formula: tex`Y=\big[\operatorname{SiLU}(XW_g^\top)\odot(XW_u^\top)\big]W_d^\top`,
    note: 'X 是各位置的输入。门控投影 g 经 SiLU 激活，与上投影 u 逐项相乘（⊙），再经下投影 d 变回原来的宽度。每个位置独立计算。',
  },
  lm_head: {
    formula: tex`z_{t,j}=\sum_d x_{t,d}W_{j,d}`,
    note: '取位置 t 的向量，与词表投影矩阵 W 的第 j 行逐项相乘再相加。得到的是候选 j 的分数，分数可以是负数。',
  },
  loss: {
    formula: tex`p_{t,j}=\frac{e^{z_{t,j}}}{\sum_k e^{z_{t,k}}}`,
    note: 'z 是词表分数。每个候选取指数，再除以该位置所有候选的指数和，得到概率 p。找到原文中下一个词元，就能读出正确答案的概率。',
  },
};

const expertRule = {
  formula: tex`Y_t=\sum_{e\in I_t} w_{t,e}\,F_e(X_t)`,
  note: '位置 t 的路由器选出一组专家 Iₜ。每位入选专家 Fₑ 处理同一份输入，再按路由权重 w 加权求和。下方显示整个专家模块的读数。',
};
const gradientNotes: Record<string,string> = {
  loss: 'p 是模型给候选的概率，正确候选减 1，其他候选减 0，再除以预测位置数 N。句末没有下一个目标，该处的交叉熵梯度为零。',
  embed_tokens: '相同编号在句中出现多次，来自各位置的查表梯度会相加。若与词表投影共享权重，表中还包含打分那一路的贡献。编号本身没有梯度。',
  lm_head: '一个词元向量影响所有候选的分数。回看输入端，来自各候选的梯度按对应权重合并。若 W 与词嵌入共用，还要合并查表支路的梯度。',
  self_attn: '同一位置的键和值可被后面多个位置使用，回传时这些位置的贡献会相加。这里记录整个注意力模块两端的梯度。',
  mlp: '梯度沿门控和上投影两条支路回传。专家模型还会经过路由，启用辅助损失时需合并它的梯度。',
};
const normalizationNote = 'r 是均方根的倒数。先把输出梯度乘以 γ 得到 u，再扣除整行共享的缩放因子带来的修正。D 是这一行的分量数。';

export function ModuleRule({op,backward}: {op:BackwardOpRecord; backward:boolean}) {
  const experts = op.block==='mlp' && op.param_grads.some(p=>p.param_name.includes('.experts.'));
  const rule = experts ? expertRule : forwardRules[op.block];
  const gradient = gradientNotes[op.block] ?? (rule===norm ? normalizationNote : op.zh_explain);
  const legacy = op.formula_latex.includes('J_f');
  const formula = legacy && op.block==='embed_tokens'
    ? tex`g_{E_i}^{\mathrm{lookup}}=\sum_{t:\,i_t=i}g_{Y_t}`
    : op.formula_latex;
  return <details className={styles.rule}>
    <summary>{backward ? '梯度怎样传回来？' : '输入怎样变成输出？'} <span>公式与符号</span></summary>
    {backward && op.formula_latex && <>
      <KatexFormula latex={formula}/>
      {formula.includes('J_') && <p>J 是输出对输入的变化率矩阵。把它转置（⊤），再乘上输出梯度，便得到这条支路回传的输入梯度。</p>}
      {op.block!=='loss' && <p>g 的下标表示对哪一项求梯度。X 是输入，Y 是输出，W 表示参数矩阵。</p>}
      <p>{legacy && rule===norm ? '每一行的分量都参与均方根的计算。改变其中一个，整行的缩放倍数都会跟着变。' : gradient}</p>
    </>}
    {rule && <>
      {backward && <strong>对照前向计算</strong>}
      <KatexFormula latex={rule.formula}/>
      <p>{rule.note}</p>
    </>}
  </details>;
}

export function LossRule({result,position}: {result:Pick<BackwardTraceSummary,'tokens'|'per_token_loss'>;position:number}) {
  const count=result.per_token_loss.length;
  const index=Math.min(position,count-1);
  const row=result.per_token_loss[index];
  if (!row) return null;
  return <div className={styles.loss}>
    <strong>第 {index+1} 个位置，读到「{result.tokens[index].display}」后预测「{row.target_token.display}」</strong>
    <p>正确答案的概率为 <b title={exactScalar(row.target_prob)}>{row.target_prob.toLocaleString('zh-CN',{style:'percent',maximumSignificantDigits:4})}</b>，这处损失为 <b title={exactScalar(row.nll_loss)}>{formatScalar(row.nll_loss)}</b>。概率越低，损失越大。</p>
    <KatexFormula latex={tex`\ell_t=-\ln p_{t,y_t},\qquad L_{\rm CE}=\frac{1}{N}\sum_{t=0}^{N-1}\ell_t`}/>
    <p>位置 t 从 0 起算，yₜ 是下一个词元的编号，ln 是自然对数。全句 {result.tokens.length} 个词元，最后一格没有下一词，所以取前 {count} 项的平均值（N = {count}）。</p>
    {row.target_prob===0 && <p>概率在浮点数中已小到显示为 0，损失仍取自直接用分数计算的交叉熵。</p>}
  </div>;
}
