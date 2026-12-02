import { useId, useRef, useState, type FormEvent } from 'react';
import { ChevronDown, Play, Settings2 } from 'lucide-react';
import { extendedApi } from '../../api/extended';
import { useAppStore } from '../../store/useAppStore';
import type { BackwardTraceSummary } from '../../types/extended';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { TrainingDiagram } from './TrainingDiagram';
import { TrainingMachine } from './TrainingMachine';
import machineStyles from './TrainingMachine.module.css';
import styles from './Backward.module.css';

const optimizerFields = [
  { name: 'lr', label: '学习率 (lr)', initial: '0.001' },
  { name: 'weight_decay', label: '权重衰减 (weight_decay)', initial: '0.01' },
  { name: 'grad_clip', label: '梯度裁剪阈值 (grad_clip)', initial: '1.0' },
  { name: 'beta1', label: '一阶衰减 (β₁)', initial: '0.9' },
  { name: 'beta2', label: '二阶衰减 (β₂)', initial: '0.999' },
  { name: 'step_num', label: '偏差校正步数 (step_num)', initial: '1' },
] as const;

export function BackwardMicroscopePanel() {
  const [view, setView] = useState<'model'|'diagram'>('model');
  const modelId = useAppStore(state => state.activeModelId);
  const globalText = useAppStore(state => state.promptText);
  const addBos = useAppStore(state => state.addBos);
  const [draft, setDraft] = useState('我爱数学，数学很有趣');
  const [syncPrompt, setSyncPrompt] = useState(false);
  const [applyUpdate, setApplyUpdate] = useState(false);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState('');
  const [trace, setTrace] = useState<{ result: BackwardTraceSummary; applied: boolean } | null>(null);
  const submitting = useRef(false);
  const formId = useId();
  const text = syncPrompt ? globalText : draft;
  const canRun = !!modelId && !!text.trim();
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
      const current = useAppStore.getState();
      if (applyUpdate) {
        if (current.activeModelId === modelId) current.setModel(modelId);
        void current.refreshModels().catch(reason => {
          setError('权重已写回，模型列表刷新失败：' + (reason instanceof Error ? reason.message : String(reason)));
        });
      }
      setTrace({ result, applied: applyUpdate });
      setEditing(false);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      submitting.current = false;
      setBusy(false);
    }
  }
  return <div className={styles.stack}>
    <form id={formId} className={styles.runForm} onSubmit={run} onInvalidCapture={() => setEditing(true)}>
      <div className={styles.runBar}>
        <button className={styles.settingsToggle} aria-label="编辑训练句子与设置" aria-expanded={editing}
          aria-controls={formId + '-settings'} type="button" disabled={busy} onClick={() => setEditing(open => !open)}>
          <Settings2 size={15} /><span>{text || '输入训练句子'}</span><ChevronDown size={13} />
        </button>
        <small>{applyUpdate ? '写回当前模型' : '模型副本'}</small>
        <button className={applyUpdate ? styles.writeButton : 'primary'} type="submit"
          disabled={!canRun || busy}><Play size={14} />{busy ? '正在训练…' : applyUpdate ? '运行训练并写回模型' : trace ? '重新运行训练' : '运行一步训练'}</button>
      </div>
      <fieldset id={formId + '-settings'} className={styles.fields} disabled={busy} hidden={!editing}>
        <div className={styles.sentence}>
          <label>训练句子 <input type="text" required value={text} onChange={event => {
            if (syncPrompt) useAppStore.setState({ promptText: event.target.value });
            else setDraft(event.target.value);
          }} /></label>
        </div>
        <label className={styles.writeSwitch}><input type="checkbox" checked={syncPrompt} onChange={event => {
            if (!event.target.checked) setDraft(globalText);
            setSyncPrompt(event.target.checked);
        }} /> 同步推理输入</label>
        <div className={styles.options}>{optimizerFields.map(field =>
          <label key={field.name}>{field.label}
            <input type="number" name={field.name} required defaultValue={field.initial}
              min={field.name === 'step_num' ? 1 : 0} max={field.name === 'step_num' ? 1000000 : undefined}
              step={field.name === 'step_num' ? 1 : 'any'} />
          </label>)}</div>
        <div className={styles.actions}>
          <label className={styles.writeSwitch}><input type="checkbox" name="apply_update" checked={applyUpdate}
            onChange={event => setApplyUpdate(event.target.checked)} />将这一步写回当前模型</label>
        </div>
      </fieldset>
      {!modelId && <p className={styles.muted}>加载模型后即可开始训练。</p>}
      {error && <p role="alert">{error}</p>}
      {trace && <div className={styles.resultTitle} role="status">
        {(busy || trace.result.text !== text) && <span>上次训练 <strong>「{trace.result.text}」</strong></span>}
        <span>总损失 <b title={exactScalar(trace.result.total_loss)}>{formatScalar(trace.result.total_loss, 4)}</b></span>
        <span>{trace.applied ? '已写回当前模型' : '副本已更新'}</span>
      </div>}
    </form>
    <div className={machineStyles.views} role="group" aria-label="训练观察方式">
      <button aria-pressed={view === 'model'} onClick={()=>setView('model')}>训练结构 3D</button>
      <button aria-pressed={view === 'diagram'} onClick={()=>setView('diagram')}>二维训练图</button>
    </div>
    {view === 'model' ? <TrainingMachine result={trace?.result} formId={formId} busy={busy} canRun={canRun} writeBack={applyUpdate}/>
      : <TrainingDiagram result={trace?.result} formId={formId} busy={busy} canRun={canRun} writeBack={applyUpdate}/>}
  </div>;
}
