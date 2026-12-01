import { useEffect, useMemo, useState } from 'react';
import { extendedApi } from '../../api/extended';
import type { AdamWCellResult, AdamWParamSummary, BackwardTraceSummary } from '../../types/extended';
import { KatexFormula } from '../common/KatexFormula';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { adamwMatrices, formatAdamWTerms } from './adamw';
import { TensorPlaneViewer } from './TensorPlaneViewer';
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
      <span className={styles.verification} data-exact={cell.verification_error === 0} title="verification_error">
        核对误差 {exactScalar(cell.verification_error)}
      </span>
    </div>
    <p className={styles.meta}>第 {cell.step_num} 步 · 学习率 {exactScalar(cell.lr)} · β₁ {exactScalar(cell.beta1)}
      {' · β₂ '}{exactScalar(cell.beta2)} · ε {exactScalar(cell.eps)} · 权重衰减 λ {exactScalar(cell.weight_decay)}</p>
    <KatexFormula latex={String.raw`m_t=\beta_1m_{t-1}+(1-\beta_1)g,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g^2`} />
    <KatexFormula latex={String.raw`\hat m_t=\frac{m_t}{1-\beta_1^t},\quad \hat v_t=\frac{v_t}{1-\beta_2^t}`} />
    <KatexFormula latex={String.raw`W_{\mathrm{new}}=W_{\mathrm{old}}-\eta\lambda W_{\mathrm{old}}-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}`} />
    <p className={styles.meta}>单步追踪将上一步的 m 和 v 初始化为零，使用设定的步数 t 进行偏置校正。</p>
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

function ParameterList({ result }: { result: BackwardTraceSummary }) {
  const [sort, setSort] = useState('update');
  const params = useMemo(() => sort === 'update'
    ? [...result.adamw_params].sort((a, b) => b.update_norm - a.update_norm)
    : result.adamw_params, [result.adamw_params, sort]);
  const [name, setName] = useState(params[0]?.param_name);
  const param = params.find(item => item.param_name === name);
  return <>
    <div className={styles.heading}>
      <h2>参数更新显微镜 <small>AdamW</small></h2>
      <label>参数排序 <select value={sort} onChange={event => setSort(event.target.value)}>
        <option value="update">更新范数降序</option><option value="original">模型原序</option>
      </select></label>
    </div>
    {params.length ? <>
      <div className={styles.tableScroll}><table className={styles.paramTable}>
        <caption>本步更新的 {params.length} 个参数</caption>
        <thead><tr><th scope="col">参数</th><th scope="col">梯度范数 ‖g‖</th>
          <th scope="col">更新范数 ‖ΔW‖</th><th scope="col">更新 / 权重</th></tr></thead>
        <tbody>{params.map(item => <tr key={item.param_name} data-selected={item === param}>
          <td><button aria-pressed={item === param} onClick={() => setName(item.param_name)}><code>{item.param_name}</code></button></td>
          <td title={exactScalar(item.grad_norm)}>{formatScalar(item.grad_norm)}</td>
          <td title={exactScalar(item.update_norm)}>{formatScalar(item.update_norm)}</td>
          <td title={item.update_to_weight_ratio === null ? '旧权重范数为零' : exactScalar(item.update_to_weight_ratio)}>
            {formatScalar(item.update_to_weight_ratio)}</td>
        </tr>)}</tbody>
      </table></div>
      {param && <ParameterMatrices key={param.param_name} result={result} param={param} />}
    </> : <p>本次追踪没有返回可检查的参数。</p>}
  </>;
}

export function AdamWInspector({ result }: { result: BackwardTraceSummary }) {
  return <section className={`panel ${styles.inspector}`}><ParameterList key={result.backward_id} result={result} /></section>;
}
