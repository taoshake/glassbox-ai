import { useMemo, useState } from 'react';
import type { BackwardOpRecord, BackwardTraceSummary } from '../../types/extended';
import { KatexFormula } from '../common/KatexFormula';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { TensorPlaneViewer } from './TensorPlaneViewer';
import { VectorValues } from './VectorValues';
import { LossRule, ModuleRule } from './TrainingFormula';
import { tokenLossRows } from './backwardTape';
import type { LossView } from './trainingGraph';
import styles from './Backward.module.css';

export function LossOverview({ result, field, tokenIndex, onSelect }: {
  result: BackwardTraceSummary; field: LossView; tokenIndex: number; onSelect: (position:number) => void;
}) {
  const rows = tokenLossRows(result.tokens, result.per_token_loss);
  const active = Math.min(tokenIndex,rows.length-1);
  const largestLoss = rows.reduce((largest, row) => Math.max(largest, row.nll_loss), 0);
  const metrics = [
    ['交叉熵损失', 'CE Loss', result.ce_loss],
    ['辅助损失', 'Aux Loss', result.aux_loss],
    ['总损失', 'Total Loss', result.total_loss],
  ] as const;
  const summary = field === 'total' || field === 'aux';
  const losses = field === 'nll' || field === 'total';
  return <section className="panel">
    {summary && <dl className={styles.metrics}>{(field === 'total' ? metrics : metrics.slice(1, 2)).map(([name, symbol, value]) =>
      <div key={name}><dt>{name} <small>{symbol}</small></dt>
        <dd title={exactScalar(value)}>{formatScalar(value)}</dd></div>)}</dl>}
    {summary && <div className={styles.lossFormula}>
      <KatexFormula latex={String.raw`L=L_{\rm CE}+L_{\rm aux}`}/>
      <span>{result.aux_loss===0 ? '本步辅助损失为 0，总损失就是各位置交叉熵的平均值。' :
        '总损失 L 把预测误差和专家路由的辅助损失相加。后者鼓励模型分散使用专家。'}</span>
    </div>}
    {losses && <LossRule result={result} position={active}/>}
    {field!=='aux' && <><p className={styles.muted}>点任一行，沿着这个位置对照它要预测的下一个词元。</p>
    <div className={styles.tokenScroll}><table className={styles.tokenTable}>
      <thead><tr><th>输入位置</th><th>读到的词元</th><th>下一个词元</th>{losses && <><th>目标概率 p</th><th>本位置损失 −ln p</th></>}</tr></thead>
      <tbody>{rows.map(({ position, contextToken, target_token, target_prob, nll_loss }) =>
        <tr key={position} data-current={position===active} onClick={()=>onSelect(position)}>
          <td title={`张量索引 ${position}`}><button aria-pressed={position===active} onClick={event=>{event.stopPropagation();onSelect(position);}}>第 {position + 1} 个</button></td><td title={contextToken?.token}>{contextToken?.display ?? '—'}</td>
          <td title={target_token.token}>{target_token.display} <small>#{target_token.id}</small></td>
          {losses && <><td title={exactScalar(target_prob)}>{target_prob.toLocaleString('zh-CN',{style:'percent',maximumSignificantDigits:5})}</td>
          <td title={exactScalar(nll_loss)}><div className={styles.lossCell}>
            <span className={styles.barTrack} aria-hidden="true"><span style={{
              width: (largestLoss > 0 ? nll_loss / largestLoss * 100 : 0) + '%',
            }} /></span><span>{formatScalar(nll_loss)}</span>
          </div></td></>}
        </tr>)}</tbody>
    </table></div></>}
  </section>;
}

export function TapeOperation({ op, result, showUpdate, tokenIndex, setTokenIndex, direction, startSide, initialParameter }: {
  op: BackwardOpRecord; result: BackwardTraceSummary; showUpdate: (name: string) => void;
  tokenIndex: number; setTokenIndex: (index: number) => void;
  direction: 'forward' | 'backward'; startSide?: 'input' | 'output';
  initialParameter?: string;
}) {
  const [paramId, setParamId] = useState(()=>op.param_grads.find(p=>p.param_name===initialParameter)?.grad_tensor_id ?? op.param_grads[0]?.grad_tensor_id);
  const selectedParam = op.param_grads.find(param => param.grad_tensor_id === paramId);
  const [side, setSide] = useState<'input' | 'output'>(startSide ?? (op.block === 'loss' ? 'input' : 'output'));
  const columns = useMemo(() => {
    const forward = side === 'input' ? op.forward_input_tensor_id : op.forward_output_tensor_id;
    const grad = side === 'input' ? op.grad_input_tensor_id : op.grad_output_tensor_id;
    return [
      { label: '前向数值', tensor: forward ? result.tensors[forward] : undefined },
      { label: '反向梯度', tensor: grad && direction === 'backward' ? result.tensors[grad] : undefined },
    ].flatMap(column => column.tensor ? [{ label: column.label, tensor: column.tensor }] : []);
  }, [result, op, side, direction]);
  const [advanced, setAdvanced] = useState(false);
  return <section className={styles.stack} aria-label="模块数值详情">
    <section className="panel">
      <ModuleRule op={op} backward={direction==='backward'} />
      {direction === 'backward' && <p className={styles.muted}>前向数值是计算时经过这里的值。梯度表示损失对这个数值的敏感程度。</p>}
      {!startSide && <div className={styles.stages} role="group" aria-label="观察算子一端">
        <button aria-pressed={side === 'output'} onClick={() => setSide('output')}>看输出端</button>
        <button aria-pressed={side === 'input'} onClick={() => setSide('input')}>看输入端</button>
      </div>}
      {direction === 'backward' && side === 'input' && !op.grad_input_tensor_id && <p className={styles.muted}>{op.block === 'embed_tokens'
        ? '词元编号是离散的，梯度会传给词嵌入表中的权重。' : '此记录没有输入端梯度。'}</p>}
      {columns.length > 0 && <VectorValues key={side} columns={columns} tokens={result.tokens}
        preferredColumn={direction === 'backward' ? columns.length - 1 : 0}
        tokenIndex={tokenIndex} setTokenIndex={setTokenIndex}
        vocabulary={(op.block === 'lm_head' && side === 'output') || (op.block === 'loss' && side === 'input')} />}
      {!columns.length && <p className={styles.muted}>这次记录没有包含该端的数值。</p>}
      {!!op.param_grads.length && <div className={styles.related}>
        <label>此算子的参数 <select value={paramId ?? op.param_grads[0].grad_tensor_id}
          onChange={event => setParamId(event.target.value)}>
          {op.param_grads.map(param => <option key={param.grad_tensor_id} value={param.grad_tensor_id}>{param.param_name}</option>)}
        </select></label>
        <button onClick={() => showUpdate((selectedParam ?? op.param_grads[0]).param_name)}>查看这个参数的更新 →</button>
      </div>}
    </section>
    {direction === 'backward' && <details className={styles.disclosure} onToggle={event => setAdvanced(event.currentTarget.open)}>
      <summary>查看梯度热力图与裁剪前的参数梯度</summary>
      {advanced && <div className={styles.stack}>
        <small title={op.op_id}>{op.zh_explain}</small>
        <div className={styles.gradients}>
          <TensorPlaneViewer tensor={result.tensors[op.grad_output_tensor_id]} title="输出端收到的梯度 ∂L/∂y" />
          {op.grad_input_tensor_id
            ? <TensorPlaneViewer tensor={result.tensors[op.grad_input_tensor_id]} title="回传至输入端的梯度 ∂L/∂x" />
            : <div className="panel"><h3>输入端梯度 ∂L/∂x</h3><p className={styles.muted}>
              {op.block === 'embed_tokens' ? '输入是离散的词元编号。词嵌入权重的梯度可在下方查看。' : '此算子没有记录输入梯度。'}
            </p></div>}
        </div>
        <section className="panel">
          <h3>关联参数的原始梯度 <small>∂L/∂W · 裁剪前</small></h3>
          {op.param_grads.length === 0
            ? <p className={styles.muted}>此算子没有可训练参数。</p>
            : <div className={styles.paramList}>{op.param_grads.map(param =>
              <button key={param.grad_tensor_id} aria-pressed={paramId === param.grad_tensor_id}
                onClick={() => setParamId(param.grad_tensor_id)}>
                <code>{param.param_name}</code><small title={exactScalar(param.grad_l2_norm)}>梯度范数 {formatScalar(param.grad_l2_norm)}</small>
                <small title={exactScalar(param.grad_max_abs)}>最大绝对值 {formatScalar(param.grad_max_abs)}</small>
              </button>)}</div>}
        </section>
        {selectedParam && <TensorPlaneViewer tensor={result.tensors[selectedParam.grad_tensor_id]}
          title={'参数梯度 ∂L/∂W · ' + selectedParam.param_name} />}
      </div>}
    </details>}
  </section>;
}
