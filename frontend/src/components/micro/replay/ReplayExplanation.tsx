import { useState } from 'react';
import type { JsonNumber, MatmulResult, OpRecord, TraceSummary } from '../../../types/api';
import { scalarText } from '../provenanceFormat';
import { KatexFormula } from '../../common/KatexFormula';
import { ProvenancePanel } from '../ProvenancePanel';
import type { ReplayContext, ReplayFrame, ReplayPlane } from './replayTypes';
import styles from './ReplayExplanation.module.css';

const termPageSize = 16;

function Numeric({ value }: { value: JsonNumber | null | undefined }) {
  const exact = scalarText(value);
  return <code title={exact}>{typeof value === 'number' && Number.isFinite(value)
    ? String(Number(value.toPrecision(7))) : exact}</code>;
}

function DotProduct({ result, op, trace }: {result: MatmulResult; op: OpRecord; trace: TraceSummary}) {
  const [page, setPage] = useState(0);
  const pv = op.op_type === 'attn.pv_matmul', qk = op.op_type === 'attn.qk_matmul';
  const [head, query, keyOrDim] = result.output_coord;
  const token = (i: number) => `第 ${i + 1} 个词元「${trace.tokens[i]?.display ?? '未知'}」`;
  const count = result.products.length, pages = Math.max(1, Math.ceil(count / termPageSize));
  const start = Math.min(page, pages - 1) * termPageSize, end = Math.min(count, start + termPageSize);
  const columns = pv ? ['提供信息的词元', '关注权重 P', '该词元的值分量 V'] :
    qk ? ['头内维度', '查询 Q', '键 K'] : ['输入维度', '输入分量', '权重分量'];
  return <section className={styles.block} aria-label="点积逐项贡献">
    <h4>{pv ? '哪些词元贡献了这个分量？' : '哪些乘积组成了这个输出？'}</h4>
    {qk && <p>{token(query)} 对 {token(keyOrDim)} 的打分来自第 {head + 1} 个头的 {result.k_len} 对数字。</p>}
    {pv && <p>{token(query)} 的第 {keyOrDim} 号分量，来自各词元的注意力权重乘以它们的同一值分量。</p>}
    <div className={styles.equation}><span>全部 {result.k_len} 项的累加 <Numeric value={result.reconstructed_sum} /></span>
      <span>记录的实际输出 <Numeric value={result.output_value} /></span>
      <span>绝对误差 <Numeric value={result.numerical_error} /></span></div>
    <div className={styles.scroll}><table>
      <thead><tr>{[...columns, '本项乘积', '累计和'].map(label => <th key={label} scope="col">{label}</th>)}</tr></thead>
      <tbody>{Array.from({length: end - start}, (_, i) => {
        const k = start + i;
        return <tr key={k}><th scope="row">{pv ? token(k) : k}</th>
          {[result.a_values[k], result.b_values[k], result.products[k], result.cumsum[k]].map((value, j) =>
            <td key={j}><Numeric value={value} /></td>)}</tr>;
      })}</tbody>
    </table></div>
    <div className={styles.paging}>
      <small>显示第 {start + 1}–{end} 项，共 {result.k_len} 项</small>
      {pages > 1 && <><button type="button" disabled={!start} onClick={() => setPage(page - 1)}>上一页贡献</button>
        <button type="button" disabled={end === count} onClick={() => setPage(page + 1)}>下一页贡献</button></>}
    </div>
  </section>;
}

function selectedValue(plane?: ReplayPlane) {
  if (!plane) return undefined;
  const row = plane.rows.indexOf(plane.coord.at(-2) ?? 0);
  const col = plane.cols.indexOf(plane.coord.at(-1) ?? 0);
  return row >= 0 && col >= 0 ? plane.values[row * plane.cols.length + col] : undefined;
}

export function ReplayExplanation({context, frame}: {context: ReplayContext; frame: ReplayFrame}) {
  const [expanded, setExpanded] = useState(false);
  const {trace, op, coord} = context;
  const {plan, provenance, actual} = frame;
  const selectedOutput = op.outputs[context.slot];
  const cell = actual.special ? scalarText(null, actual.special) : scalarText(actual.value);
  const token = (i: number) => `第 ${i + 1} 个词元「${trace.tokens[i]?.display ?? '未知'}」`;
  const moe = provenance?.kind === 'moe_route' ? provenance : undefined;
  return <section className={styles.block} aria-label="当前三维格子的计算过程">
    <h3>选中的格子怎样得到？</h3>
    <div className={styles.equation}>
      <span>输出槽 <b>{selectedOutput.slot}</b> · 原始坐标 <code>[{coord.join(', ')}]</code></span>
      <span>实际输出 <strong data-replay-value={cell}>{cell}</strong></span>
    </div>
    {plan.facts?.length ? <dl className={styles.facts}>{plan.facts.map(item =>
      <div key={item.label}><dt>{item.label}</dt><dd>{item.value}</dd></div>)}</dl> : null}
    {plan.planes.some(p => p.role !== 'output') && <div className={styles.inputs}>
      {frame.planes.filter(p => p.role !== 'output').map(p => <span key={p.key}>
        {p.title} <code>[{p.coord.join(', ')}]</code> = <Numeric value={selectedValue(p)}/>
      </span>)}
    </div>}
    {provenance?.kind === 'matmul' && <DotProduct result={provenance} op={op} trace={trace} />}
    {provenance?.kind === 'elementwise' && <p className={styles.rule}>该格的算式 <code>{provenance.formula_substituted}</code>，实际输出 <strong>{cell}</strong></p>}
    {op.op_type === 'attn.softmax_exp' && <p className={styles.rule}>该格按 exp(分数 − 行最大值) 计算：exp(
      <Numeric value={selectedValue(frame.planes.find(p => p.slot === 'scores'))} /> − <Numeric value={selectedValue(frame.planes.find(p => p.slot === 'row_max'))} />)，实际输出 <strong>{cell}</strong>。</p>}
    {provenance?.kind === 'lookup' && <p>「{provenance.token_text}」的编号是 {provenance.token_id}。读取嵌入表的索引 [{provenance.weight_row_index}, {provenance.dim_idx}]，取出的数就是输出。</p>}
    {moe && <section className={styles.block}>
      <h4>{token(moe.token_idx)} 的专家分工</h4>
      <div className={styles.scroll}><table><thead><tr>
        <th>入选槽</th><th>专家编号</th><th>原始路由概率</th><th>入选权重</th>
        {op.op_type === 'moe.weighted_combine' && <><th>该专家的分量</th><th>重算贡献 · 权重 × 分量</th></>}
      </tr></thead><tbody>{moe.selected_experts.map((expert, i) => {
        const w = moe.selected_weights[i], x = moe.expert_outputs_at_dim[i];
        return <tr key={expert}><th scope="row">{i}</th><td>{expert}</td>
          <td><Numeric value={moe.expert_probs[expert]}/></td><td><Numeric value={w}/></td>
          {op.op_type === 'moe.weighted_combine' && <><td><Numeric value={x}/></td>
            <td>{typeof w === 'number' && typeof x === 'number' ? <Numeric value={Math.fround(w * x)}/> : '见完整算式'}</td></>}
        </tr>;
      })}</tbody></table></div>
      {op.op_type === 'moe.weighted_combine' && <p>各项加总 <Numeric value={moe.combined_value}/> · 记录值 <Numeric value={actual.value}/></p>}
    </section>}
    {provenance && <details className={styles.details} onToggle={event => setExpanded(event.currentTarget.open)}>
      <summary>检查完整公式与精度</summary>{expanded && <ProvenancePanel result={provenance} op={op} trace={trace}/>}
    </details>}
    {!provenance && !op.attributes.surgery_modified && <details className={styles.details}>
      <summary>查看本步的运算规则</summary><p>{op.zh_explain}</p>
      {op.formula_latex && <KatexFormula latex={op.formula_latex}/>}
    </details>}
  </section>;
}
