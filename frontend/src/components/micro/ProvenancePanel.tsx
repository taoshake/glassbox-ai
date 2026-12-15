import type { OpRecord, ProvenanceResult, TraceSummary } from '../../types/api';
import { formatScalar } from '../common/ScalarFormat';
import { ElementwiseMicroscope } from './ElementwiseMicroscope';
import { LookupMicroscope } from './LookupMicroscope';
import { MatmulMicroscope } from './MatmulMicroscope';
import { MoeRouteMicroscope } from './MoeRouteMicroscope';
import { RmsNormMicroscope } from './RmsNormMicroscope';
import { RopeMicroscope } from './RopeMicroscope';
import { SoftmaxMicroscope } from './SoftmaxMicroscope';
import { fieldText, formatProvenance } from './provenanceFormat';
import styles from './Microscope.module.css';

export function explainCell(result: ProvenanceResult, op: OpRecord, trace?: TraceSummary) {
  const token = (i: number) => trace?.tokens[i] ? `「${trace.tokens[i].display}」` : `第 ${i + 1} 个词元`;
  if (result.kind === 'matmul') {
    const [row, col, key] = result.output_coord;
    if (op.op_type === 'attn.qk_matmul') return `${token(col)} 对 ${token(key)} 的注意力打分：把查询向量和键向量中的 ${result.k_len} 对数字两两相乘，再把乘积相加。`;
    if (op.op_type === 'attn.pv_matmul') return `${token(col)} 的第 ${key+1} 个分量（编号 ${key}），来自这行的注意力权重乘以各位置的值，再把 ${result.k_len} 项相加。`;
    if (op.op_type === 'lm_head.proj') {
      const word = trace?.next_token.top_candidates.find(item => item.id === col)?.display
        ?? (trace?.next_token.sampled_token_id === col ? trace.next_token.sampled_token_text : undefined);
      return `在 ${token(row)} 这个位置，把隐藏向量和候选${word ? '词元「' + word + '」' : '编号 ' + col}的权重逐项相乘，${result.k_len} 个乘积的和就是它的词表分数。`;
    }
    return `取输入向量和这列输出使用的权重，将 ${result.k_len} 对数字两两相乘，再把乘积相加。`;
  }
  if (result.kind === 'lookup') return `用「${result.token_text}」的编号找到嵌入表中编号为 ${result.weight_row_index} 的行，再取分量 ${result.dim_idx} 的数。`;
  if (result.kind === 'rope') return `第 ${result.token_idx+1} 个词元的位置和分量频率决定转角，分量 ${result.dim_a} 与 ${result.dim_b} 一起旋转。`;
  if (result.kind === 'softmax') {
    const target = op.op_type === 'attn.softmax_prob'
      ? `${token(result.row_coord.at(-1) ?? 0)} 分给${token(result.col_idx)}的注意力权重`
      : op.op_type === 'moe.router_softmax' ? `编号 ${result.col_idx} 的专家获得的路由概率` : `词元编号 ${result.col_idx} 的概率`;
    return `这里计算${target}。先减去本行最大值，再取指数，最后除以全行的指数总和。下方按原始分数重算，末位可能与记录略有差异。`;
  }
  if (result.kind === 'moe_route') return `路由器为 ${token(result.token_idx)} 选择专家，并计算选中专家各占的权重。`;
  if (result.kind === 'rmsnorm') return `归一化使用整行数字的平方均值调节尺度。这里查看${op.display_name.split(' (')[0]}这一步所选位置的结果。`;
  return op.zh_explain;
}

export function ProvenancePanel({ result, op, trace }: { result: ProvenanceResult; op: OpRecord; trace?: TraceSummary }) {
  const summary = formatProvenance(result);
  const substitution = result.kind === 'rmsnorm' && op.op_type === 'rmsnorm.pow2'
    ? `(${fieldText(result, 'x_val')})²` : summary.formula;
  const verified = result.numerical_error !== null && Number.isFinite(result.numerical_error) && result.numerical_error < 1e-4;
  const errorText = result.numerical_error === null ? summary.error : result.numerical_error.toExponential(2);
  let view;
  switch (result.kind) {
    case 'matmul': view = <MatmulMicroscope result={result} opType={op.op_type} tokens={trace?.tokens} />; break;
    case 'rmsnorm': view = <RmsNormMicroscope result={result} opType={op.op_type} />; break;
    case 'rope': view = <RopeMicroscope result={result} />; break;
    case 'softmax': view = <SoftmaxMicroscope result={result} opType={op.op_type} tokens={trace?.tokens} />; break;
    case 'elementwise': view = <ElementwiseMicroscope result={result} />; break;
    case 'lookup': view = <LookupMicroscope result={result} op={op} />; break;
    case 'moe_route': view = <MoeRouteMicroscope result={result} />; break;
  }
  return <section className={`panel ${styles.panel}`} aria-label="标量微计算器显微镜">
    <h3>{summary.title}</h3>
    <p className={styles.explanation}>{explainCell(result, op, trace)}</p>
    <div className={styles.summary}><span>选中的输出 <strong title={summary.output}>
      {result.output_value === null ? summary.output : formatScalar(result.output_value, 6)}</strong></span>
      <small>坐标 [{result.output_coord.join(', ')}]</small>
    </div>
    <details className={styles.verification}>
      <summary data-verified={verified || undefined} title={`逐项核对的绝对误差：${errorText}`}>
        {verified ? '✓ 精度核对通过' : result.numerical_error === null ? '查看特殊值核对' : '查看核对误差'}
      </summary>
      <p>本次运算的完整输出 <code>{summary.output}</code><br/>按公式重算 <code>{summary.reconstructed}</code><br/>
        两者的绝对误差 <code>{summary.error}</code>。{result.numerical_error !== null && '误差小于 0.0001 时显示通过。'}</p>
    </details>
    <details><summary>查看代入数字的算式</summary><code className={styles.formula}>{substitution}</code></details>
    {view}
  </section>;
}
