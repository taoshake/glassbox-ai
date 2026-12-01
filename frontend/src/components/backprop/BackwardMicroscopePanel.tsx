import { useMemo, useRef, useState, type FormEvent } from 'react';
import { extendedApi } from '../../api/extended';
import { useAppStore } from '../../store/useAppStore';
import type { BackwardOpRecord, BackwardTraceSummary } from '../../types/extended';
import { KatexFormula } from '../common/KatexFormula';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { AdamWInspector } from './AdamWInspector';
import { TensorPlaneViewer } from './TensorPlaneViewer';
import { orderedBackwardOps, tokenLossRows } from './backwardTape';
import styles from './Backward.module.css';

const optimizerFields = [
  { name: 'lr', label: '学习率 (lr)', initial: '0.001' },
  { name: 'weight_decay', label: '权重衰减 (weight_decay)', initial: '0.01' },
  { name: 'grad_clip', label: '梯度裁剪阈值 (grad_clip)', initial: '1.0' },
  { name: 'beta1', label: '一阶衰减 (β₁)', initial: '0.9' },
  { name: 'beta2', label: '二阶衰减 (β₂)', initial: '0.999' },
  { name: 'step_num', label: '偏差校正步数 (step_num)', initial: '1' },
] as const;

function LossOverview({ result }: { result: BackwardTraceSummary }) {
  const rows = tokenLossRows(result.tokens, result.per_token_loss);
  const largestLoss = rows.reduce((largest, row) => Math.max(largest, row.nll_loss), 0);
  const metrics = [
    ['交叉熵损失', 'CE Loss', result.ce_loss],
    ['辅助损失', 'Aux Loss', result.aux_loss],
    ['总损失', 'Total Loss', result.total_loss],
    ['裁剪前梯度范数', '‖g‖₂', result.grad_global_norm_before_clip],
    ['裁剪后梯度范数', '‖g′‖₂', result.grad_global_norm_after_clip],
    ['裁剪系数', 'clip_coef', result.clip_coef],
  ] as const;
  return <section className="panel">
    <h2>损失与梯度总览</h2>
    <dl className={styles.metrics}>{metrics.map(([name, symbol, value]) =>
      <div key={name}><dt>{name} <small>{symbol}</small></dt>
        <dd title={exactScalar(value)}>{formatScalar(value)}</dd></div>)}</dl>
    <h3>逐词元预测损失 <small>Token NLL</small></h3>
    <div className={styles.tokenScroll}><table className={styles.tokenTable}>
      <thead><tr><th>输入位置</th><th>前缀末词元</th><th>预测目标</th><th>目标概率 p</th><th>负对数似然 −log(p)</th></tr></thead>
      <tbody>{rows.map(({ position, contextToken, target_token, target_prob, nll_loss }) =>
        <tr key={position}>
          <td>{position}</td><td title={contextToken?.token}>{contextToken?.display ?? '—'}</td>
          <td title={target_token.token}>{target_token.display} <small>#{target_token.id}</small></td>
          <td title={exactScalar(target_prob)}>{formatScalar(target_prob)}</td>
          <td title={exactScalar(nll_loss)}><div className={styles.lossCell}>
            <span className={styles.barTrack} aria-hidden="true"><span style={{
              width: (largestLoss > 0 ? nll_loss / largestLoss * 100 : 0) + '%',
            }} /></span><span>{formatScalar(nll_loss)}</span>
          </div></td>
        </tr>)}</tbody>
    </table></div>
  </section>;
}

function TapeOperation({ op, result }: { op: BackwardOpRecord; result: BackwardTraceSummary }) {
  const [paramId, setParamId] = useState<string | null>(null);
  const selectedParam = op.param_grads.find(param => param.grad_tensor_id === paramId);
  return <section className={styles.stack} aria-label="反向算子详情">
    <section className="panel">
      <small>{op.op_id}</small><h2>{op.name}</h2>
      <p>{op.zh_explain}</p>
      <KatexFormula latex={String.raw`\nabla_x L = J_f(x)^\top\,\nabla_y L`} />
      {op.block === 'loss' && <div className={styles.lossFormula}>
        <span>交叉熵对预测分数的梯度</span><KatexFormula latex={op.formula_latex} />
      </div>}
    </section>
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
  </section>;
}

function GradientTape({ result }: { result: BackwardTraceSummary }) {
  const ops = useMemo(() => orderedBackwardOps(result.backward_ops), [result.backward_ops]);
  const [opId, setOpId] = useState(ops[0]?.op_id);
  const selected = ops.find(op => op.op_id === opId);
  return <div className={styles.tape}>
    <aside className="panel">
      <h2>反向执行磁带</h2><small>损失 → 词嵌入 · {ops.length} 个算子</small>
      <div className={styles.tapeRows}>{ops.map(op => <button key={op.op_id} aria-pressed={op.op_id === opId}
        onClick={() => setOpId(op.op_id)}>
        <small>#{op.op_index} · {op.layer_idx === null ? '全局' : '层 ' + op.layer_idx}</small>
        <span>{op.name}</span>
      </button>)}</div>
    </aside>
    {selected ? <TapeOperation key={selected.op_id} op={selected} result={result} />
      : <p className="panel">此次追踪没有记录反向算子。</p>}
  </div>;
}

export function BackwardMicroscopePanel() {
  const modelId = useAppStore(state => state.activeModelId);
  const globalText = useAppStore(state => state.promptText);
  const addBos = useAppStore(state => state.addBos);
  const [draft, setDraft] = useState('我爱数学，数学很有趣');
  const [syncPrompt, setSyncPrompt] = useState(false);
  const [applyUpdate, setApplyUpdate] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [trace, setTrace] = useState<{ result: BackwardTraceSummary; applied: boolean } | null>(null);
  const submitting = useRef(false);
  const text = syncPrompt ? globalText : draft;
  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!modelId || submitting.current || !text.trim()) return;
    const data = new FormData(event.currentTarget);
    const lr = Number(data.get('lr')), gradClip = Number(data.get('grad_clip'));
    const beta1 = Number(data.get('beta1')), beta2 = Number(data.get('beta2'));
    if (lr <= 0 || gradClip <= 0) {
      setError('学习率与梯度裁剪阈值必须大于 0。');
      return;
    }
    if (beta1 >= 1 || beta2 >= 1) {
      setError('AdamW 的 β₁ 与 β₂ 必须小于 1。');
      return;
    }
    submitting.current = true;
    setBusy(true);
    setError('');
    try {
      const result = await extendedApi.runBackward({
        model_id: modelId, text, add_bos: addBos, lr, grad_clip: gradClip, beta1, beta2,
        weight_decay: Number(data.get('weight_decay')), step_num: Number(data.get('step_num')),
        apply_update: applyUpdate,
      });
      setTrace({ result, applied: applyUpdate });
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      submitting.current = false;
      setBusy(false);
    }
  }
  return <div className={styles.stack}>
    <form className="panel" onSubmit={run}>
      <h2>单步训练配置</h2>
      <fieldset className={styles.fields} disabled={busy}>
        <div className={styles.sentence}>
          <label>训练句子 <input type="text" required value={text} onChange={event => {
            if (syncPrompt) useAppStore.setState({ promptText: event.target.value });
            else setDraft(event.target.value);
          }} /></label>
          <label><input type="checkbox" checked={syncPrompt} onChange={event => {
            if (!event.target.checked) setDraft(globalText);
            setSyncPrompt(event.target.checked);
          }} /> 同步全局提示词</label>
        </div>
        <div className={styles.options}>{optimizerFields.map(field =>
          <label key={field.name}>{field.label}
            <input type="number" name={field.name} required defaultValue={field.initial}
              min={field.name === 'step_num' ? 1 : 0} max={field.name === 'step_num' ? 1000000 : undefined}
              step={field.name === 'step_num' ? 1 : 'any'} />
          </label>)}</div>
        <div className={styles.actions}>
          <label className={styles.writeSwitch}><input type="checkbox" name="apply_update" checked={applyUpdate}
            onChange={event => setApplyUpdate(event.target.checked)} />实际写回权重 (apply_update)</label>
          <span>{applyUpdate ? '本次运行将修改当前模型。' : '预览模式'}</span>
          <button className={applyUpdate ? styles.writeButton : 'primary'} type="submit"
            disabled={!modelId || !text.trim() || busy}>{busy ? '正在计算反向传播…' : '运行一次反向传播追踪'}</button>
        </div>
      </fieldset>
      {!modelId && <p className={styles.muted}>请先在模型中心加载模型。</p>}
      {error && <p role="alert">{error}</p>}
    </form>
    {trace && trace.result.model_id === modelId && <>
      <div className={styles.resultTitle}><span>追踪语句</span><strong>{trace.result.text}</strong>
        <small>{trace.applied ? '已写回模型' : '权重更新预览'}</small></div>
      <LossOverview result={trace.result} />
      <GradientTape key={trace.result.backward_id} result={trace.result} />
      <AdamWInspector key={'adamw-' + trace.result.backward_id} result={trace.result} />
    </>}
  </div>;
}
