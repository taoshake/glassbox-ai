import { useEffect, useMemo, useState } from 'react';
import { extendedApi } from '../../api/extended';
import type { AdamWCellResult, AdamWParamSummary, BackwardTraceSummary } from '../../types/extended';
import { KatexFormula } from '../common/KatexFormula';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { adamwMatrices, formatAdamWTerms } from './adamw';
import { TensorPlaneViewer } from './TensorPlaneViewer';
import { VectorValues } from './VectorValues';
import type { OptimizerView } from './trainingGraph';
import styles from './Backprop.module.css';

function AdamWCell({ backwardId, paramName, coord }: {
  backwardId: string; paramName: string; coord: number[];
}) {
  const [cell, setCell] = useState<AdamWCellResult>();
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    extendedApi.adamwCell(backwardId, paramName, coord).then(value => {
      if (current) setCell(value);
    }).catch(reason => {
      if (current) setError(reason instanceof Error ? reason.message : '读取单元格失败。');
    });
    return () => { current = false; };
  }, [backwardId, paramName, coord, attempt]);

  if (error) return <div role="alert">{error} <button onClick={() => {
    setError(''); setAttempt(value => value + 1);
  }}>重试</button></div>;
  if (!cell) return <p role="status">正在读取 AdamW 单元格…</p>;
  return <section className={styles.cell} aria-label="AdamW 单元格核对">
    <div className={styles.heading}><h3>单元格更新 <code>[{coord.join(', ')}]</code></h3>
      <span className={styles.verification} data-exact={cell.verification_error === 0} title="旧权重加上实测变化量，再与新权重相减，取差的绝对值">
        核对误差 {exactScalar(cell.verification_error)}
      </span>
    </div>
    <p className={styles.meta}>校正步数 t = {cell.step_num} · 学习率 η = {exactScalar(cell.lr)} · β₁ {exactScalar(cell.beta1)}
      {' · β₂ '}{exactScalar(cell.beta2)} · ε {exactScalar(cell.eps)} · 权重衰减 λ {exactScalar(cell.weight_decay)}</p>
    <p className={styles.insight}>这个权重从 <b>{formatScalar(cell.w_old)}</b> 变为 <b>{formatScalar(cell.w_new)}</b>，实际变化 ΔW = {formatScalar(cell.delta_w)}。
      本步裁剪后的梯度 g = {formatScalar(cell.grad)}，{cell.grad === 0 ? '自适应项为零。' : `自适应项使权重${cell.grad > 0 ? '减小' : '增大'}。`}还要计入权重衰减，才得到最终结果。</p>
    <strong>先记录方向和大小</strong>
    <KatexFormula latex={String.raw`\begin{aligned}m_t&=\beta_1m_{t-1}+(1-\beta_1)g\\v_t&=\beta_2v_{t-1}+(1-\beta_2)g^2\end{aligned}`} />
    <p className={styles.meta}>m 累积梯度，v 累积梯度平方。β₁ 和 β₂ 分别控制保留多少历史。本页的两项历史都从 0 开始。</p>
    <strong>再校正零初值的影响</strong>
    <KatexFormula latex={String.raw`\hat m_t=\frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t}`} />
    <p className={styles.meta}>带帽的 m 和 v 是校正后的值。这里的 t 是设置中指定的校正步数，本次只做一次更新。</p>
    <strong>最后合并衰减和自适应调整</strong>
    <KatexFormula latex={String.raw`W_{\mathrm{new}}=(1-\eta\lambda)W_{\mathrm{old}}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}`} />
    <p className={styles.meta}>η 控制更新幅度，λ 决定衰减强度。分母中的 ε 避免除以零。对照下方两项，看它们各改变了多少。</p>
    <dl className={styles.values}>{formatAdamWTerms(cell).map(({ field, label, value }) =>
      <div key={field}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    <p>代入本次更新 <code className={styles.equation}>{cell.formula_substituted}</code></p>
    <p className={styles.meta}>核对误差为 |W_old + ΔW − W_new|，其中 ΔW 取自实际更新前后的 float32 权重差。</p>
  </section>;
}

function ParameterMatrices({ result, param }: { result: BackwardTraceSummary; param: AdamWParamSummary }) {
  const [matrixIndex, setMatrixIndex] = useState(0);
  const [coord, setCoord] = useState<number[] | null>(null);
  const { field, label } = adamwMatrices[matrixIndex];
  return <div className={styles.details}>
    <h3 className={styles.paramName}><code>{param.param_name}</code></h3>
    <div role="group" aria-label="AdamW 六元组矩阵" className={styles.controls}>
      {adamwMatrices.map((matrix, index) =>
        <button key={matrix.field} aria-pressed={matrixIndex === index} onClick={() => setMatrixIndex(index)}>
          {matrix.label}
        </button>)}
    </div>
    <TensorPlaneViewer title={label} tensor={result.tensors[param[field]]} selectedCoord={coord} onSelect={setCoord} />
    {coord ? <AdamWCell key={coord.join(',')} backwardId={result.backward_id} paramName={param.param_name} coord={coord} />
      : <p className={styles.meta}>点击热力图或数值表中的单元格，查看这一坐标的动量、衰减项和实际权重变化。</p>}
  </div>;
}

function WeightVector({ result, param, field }: { result: BackwardTraceSummary; param: AdamWParamSummary; field: OptimizerView }) {
  const columns = useMemo(() => {
    const gradient = { label: '裁剪后梯度 g', tensor: result.tensors[param.grad_tensor_id] };
    const old = { label: '更新前', tensor: result.tensors[param.w_old_tensor_id] };
    if (field === 'old') return [old];
    if (field === 'first') return [gradient, { label: '一阶动量 m', tensor: result.tensors[param.m_tensor_id] }];
    if (field === 'second') return [gradient, { label: '二阶动量 v', tensor: result.tensors[param.v_tensor_id] }];
    if (field === 'gradient') {
      const raw = result.backward_ops.flatMap(op => op.param_grads).find(ref => ref.param_name === param.param_name);
      const tensor = raw && result.tensors[raw.grad_tensor_id];
      return tensor ? [{ label: '裁剪前梯度', tensor }, gradient] : [gradient];
    }
    return [old, gradient, { label: '变化量 ΔW', tensor: result.tensors[param.delta_w_tensor_id], signed: true },
      { label: '更新后', tensor: result.tensors[param.w_new_tensor_id] }];
  }, [param, result, field]);
  const [matrices, setMatrices] = useState(false);
  if (columns.some(column => !column.tensor)) return <p role="alert">本步缺少该参数的更新张量。</p>;
  const embedding = param.param_name === 'model.embed_tokens.weight';
  return <>
    <div className={styles.weightIntro}><h3>{embedding ? '一个词元的权重向量' : '这个参数的权重向量'}</h3>
      <span>形状 [{param.shape.join(' × ')}]</span></div>
    <p className={styles.explain}>{embedding && '词表中的每一行对应一个词元。'}点选一行，比较同一坐标的更新；再点坐标查看公式。</p>
    <VectorValues columns={columns} tokens={result.tokens} tokenRows={embedding} preferredColumn={columns.length - 1}
      renderDetail={coord => <AdamWCell key={coord.join(',')} backwardId={result.backward_id} paramName={param.param_name} coord={coord} />} />
    <details className={styles.more} onToggle={event => setMatrices(event.currentTarget.open)}>
      <summary>查看动量与完整矩阵</summary>
      {matrices && <ParameterMatrices result={result} param={param} />}
    </details>
  </>;
}

export function AdamWInspector({ result, field, name, onSelect }: {
  result: BackwardTraceSummary; field: OptimizerView; name?: string; onSelect: (name: string) => void;
}) {
  const [sort, setSort] = useState('original');
  const params = useMemo(() => sort === 'update'
    ? [...result.adamw_params].sort((a, b) => b.update_norm - a.update_norm)
    : result.adamw_params, [result.adamw_params, sort]);
  const param = params.find(item => item.param_name === (name ?? 'model.embed_tokens.weight')) ?? params[0];
  return <section className={`panel ${styles.inspector}`}>
    {param ? <>
      {field === 'gradient' && <div className={styles.insight}>
        <KatexFormula latex={String.raw`g=c\,g_{\rm raw},\qquad c=\min\left(1,\frac{C}{\lVert g_{\rm raw}\rVert_2+10^{-6}}\right)`} />
        把所有参数的原始梯度放在一起量长度。C 是裁剪阈值，每个梯度都乘以同一个系数 c = {formatScalar(result.clip_coef)}。
        整体长度由 {formatScalar(result.grad_global_norm_before_clip)} 变为 {formatScalar(result.grad_global_norm_after_clip)}。</div>}
      <div className={styles.controls}><label>查看参数 <select value={param.param_name} onChange={event => onSelect(event.target.value)}>
        {params.map(item => <option key={item.param_name}>{item.param_name}</option>)}</select></label>
        <label>排序 <select value={sort} onChange={event => setSort(event.target.value)}>
          <option value="original">模型顺序</option><option value="update">变化量范数降序</option></select></label></div>
      <WeightVector key={param.param_name} result={result} param={param} field={field} />
      <small>此参数裁剪后的梯度范数 {formatScalar(param.grad_norm)} · 更新范数 {formatScalar(param.update_norm)} · 更新范数 / 旧权重范数 {formatScalar(param.update_to_weight_ratio)}</small>
    </> : <p>本次追踪没有返回可检查的参数。</p>}
  </section>;
}
