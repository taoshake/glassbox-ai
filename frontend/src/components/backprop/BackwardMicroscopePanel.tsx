import { useId, useRef, useState, type FormEvent } from 'react';
import { CheckCircle2, Copy, PencilLine, Play, Settings2, TriangleAlert } from 'lucide-react';
import { extendedApi } from '../../api/extended';
import { useAppStore } from '../../store/useAppStore';
import type { BackwardTraceSummary } from '../../types/extended';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { TrainingDiagram } from './TrainingDiagram';
import { TrainingMachine } from './TrainingMachine';
import styles from './Backward.module.css';

const optimizerFields = [
  { name: 'lr', label: '学习率 η', initial: '0.001', hint:'控制这一步调整的幅度。' },
  { name: 'weight_decay', label: '权重衰减 λ', initial: '0.01', hint:'设为 0 可去掉衰减项。' },
  { name: 'grad_clip', label: '梯度裁剪阈值 C', initial: '1.0', hint:'限制全部参数的梯度总长度。' },
  { name: 'beta1', label: '一阶衰减 β₁', initial: '0.9', hint:'当前梯度的占比为 1 − β₁。' },
  { name: 'beta2', label: '二阶衰减 β₂', initial: '0.999', hint:'梯度平方的占比为 1 − β₂。' },
  { name: 'step_num', label: '偏差校正步数 t', initial: '1', hint:'只改变校正系数，始终训练一步。' },
] as const;

export function BackwardMicroscopePanel({view}: {view:'model'|'diagram'}) {
  const modelId = useAppStore(state => state.activeModelId);
  const globalText = useAppStore(state => state.promptText);
  const globalBos = useAppStore(state => state.addBos);
  const [localBos,setLocalBos] = useState(globalBos);
  const [options,setOptions] = useState<Record<string,string>>(()=>Object.fromEntries(optimizerFields.map(field=>[field.name,field.initial])));
  const [draft, setDraft] = useState('我爱数学，数学很有趣');
  const [syncPrompt, setSyncPrompt] = useState(false);
  const [applyUpdate, setApplyUpdate] = useState(false);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);
  const [error, setError] = useState('');
  const [trace, setTrace] = useState<{ result: BackwardTraceSummary; applied: boolean; settings:string } | null>(null);
  const submitting = useRef(false);
  const formId = useId();
  const text = syncPrompt ? globalText : draft;
  const addBos = syncPrompt ? globalBos : localBos;
  const settings = JSON.stringify([text,addBos,applyUpdate,...optimizerFields.map(field=>Number(options[field.name]))]);
  const stale = !!trace && trace.settings !== settings;
  const updatedCopy = trace && !trace.applied && !stale;
  const canRun = !!modelId && !!text.trim();
  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!modelId || submitting.current || !text.trim()) return;
    const lr = Number(options.lr), gradClip = Number(options.grad_clip);
    const beta1 = Number(options.beta1), beta2 = Number(options.beta2);
    if (lr <= 0 || gradClip <= 0) {
      setEditing(true);
      setError('学习率与梯度裁剪阈值必须大于 0。');
      return;
    }
    if (beta1 >= 1 || beta2 >= 1) {
      setEditing(true);
      setError('AdamW 的 β₁ 与 β₂ 必须小于 1。');
      return;
    }
    submitting.current = true;
    setBusy(true);
    setError('');
    try {
      const result = await extendedApi.runBackward({
        model_id: modelId, text, add_bos: addBos, lr, grad_clip: gradClip, beta1, beta2,
        weight_decay: Number(options.weight_decay), step_num: Number(options.step_num),
        apply_update: applyUpdate,
      });
      const current = useAppStore.getState();
      if (applyUpdate) {
        if (current.activeModelId === modelId) current.setModel(modelId);
        void current.refreshModels().catch(reason => {
          setError('权重已写回，模型列表刷新失败：' + (reason instanceof Error ? reason.message : String(reason)));
        });
      }
      setTrace({ result, applied: applyUpdate, settings });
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
        <label className={styles.sentence}><PencilLine size={16}/>训练句子
          <input type="text" required disabled={busy} value={text} placeholder="输入一句话" onChange={event => {
            if (syncPrompt) useAppStore.setState({ promptText:event.target.value });
            else setDraft(event.target.value);
          }}/>
        </label>
        <small data-write={applyUpdate} role="status">
          {applyUpdate ? <TriangleAlert size={14}/> : updatedCopy ? <CheckCircle2 size={14}/> : <Copy size={14}/>}
          {applyUpdate ? '写回当前模型' : updatedCopy ? '副本已更新' : '模型副本'}
        </small>
        <button className={styles.settingsToggle} aria-label="编辑训练句子与设置" aria-expanded={editing}
          aria-controls={formId + '-settings'} type="button" disabled={busy} onClick={() => setEditing(open => !open)}>
          <Settings2 size={15} />训练设置
        </button>
        <button className={applyUpdate ? styles.writeButton : 'primary'} type="submit"
          disabled={!canRun || busy}><Play size={14} />{busy ? '正在训练…' : applyUpdate ? '运行训练并写回模型' : trace ? '重新运行训练' : '运行一步训练'}</button>
      </div>
      <fieldset id={formId + '-settings'} className={styles.fields} disabled={busy} hidden={!editing}>
        <div className={styles.options}>{optimizerFields.map(field =>
          <label key={field.name}>{field.label}
            <input type="number" name={field.name} required value={options[field.name]}
              onChange={e=>setOptions({...options,[field.name]:e.target.value})}
              min={field.name === 'step_num' ? 1 : 0} max={field.name === 'step_num' ? 1000000 : undefined}
              step={field.name === 'step_num' ? 1 : 'any'} />
            <small>{field.hint}</small>
          </label>)}</div>
        <div className={styles.actions}>
          <label className={styles.writeSwitch}><input type="checkbox" checked={syncPrompt} onChange={event => {
            if (!event.target.checked) {setDraft(globalText);setLocalBos(globalBos);}
            setSyncPrompt(event.target.checked);
          }} /> 同步推理输入</label>
          <label className={styles.writeSwitch}><input type="checkbox" checked={addBos} onChange={event=>{
            if (syncPrompt) useAppStore.setState({addBos:event.target.checked});
            else setLocalBos(event.target.checked);
          }}/> 添加起始词元（BOS）</label>
          <label className={styles.writeSwitch}><input type="checkbox" name="apply_update" checked={applyUpdate}
            onChange={event => setApplyUpdate(event.target.checked)} />将这一步写回当前模型</label>
        </div>
        <p className={styles.settingHint}>{syncPrompt ? '同步开启。修改句子或起始词元也会改变推理页的输入。' : '当前句子和起始词元可独立修改。'}
          {applyUpdate ? '运行后会替换当前模型的权重。' : '每次从当前权重复制一份进行练习。'}本页每次从零动量开始，想保留动量请用「连续训练与检查点」。</p>
      </fieldset>
      {!modelId && <p className={styles.muted}>加载模型后即可开始训练。</p>}
      {error && <p role="alert">{error}</p>}
      {trace && (trace.applied || busy || stale || view==='diagram') && <div className={styles.resultTitle} role="status">
        {(busy || stale) && <span>下方是上次训练 <strong>「{trace.result.text}」</strong>{stale && !busy && '。输入或设置已变，重新运行后更新读数。'}</span>}
        <span>总损失 <b title={exactScalar(trace.result.total_loss)}>{formatScalar(trace.result.total_loss, 4)}</b></span>
        {trace.applied && <span><CheckCircle2 size={14}/>已写回当前模型</span>}
      </div>}
    </form>
    <TrainingMachine active={view==='model'} result={trace?.result} formId={formId} busy={busy} canRun={canRun} writeBack={applyUpdate}/>
    <TrainingDiagram active={view==='diagram'} result={trace?.result} formId={formId} busy={busy} canRun={canRun} writeBack={applyUpdate}/>
  </div>;
}
