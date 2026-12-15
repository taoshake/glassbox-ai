import { ExperimentPlan } from './ExperimentPlan';
import { useId, useMemo, useState, type FormEvent } from 'react';
import { extendedApi } from '../../api/extended';
import { KatexFormula } from '../common/KatexFormula';
import { useAppStore } from '../../store/useAppStore';
import type { ActivationPatchingResult } from '../../types/extended';
import { EffectLegend, EffectMatrix } from './EffectMatrix';
import { signedBars } from './causal';
import { ChangedSettings, formatNumber, InterpChart, styles, useExperiment, type PanelProps } from './shared';

function PatchingResult({ result }: { result: ActivationPatchingResult }) {
  const mlpChart = useMemo(() => signedBars(result.mlp_effects.map((value, index) => ({
    label: `第 ${index + 1} 层 · 前馈网络`, value,
  })), '修补后的得分变化'), [result.mlp_effects]);
  const tokenColumns = result.clean_tokens.map((token, index) => {
    const other = result.corrupted_tokens[index];
    return other && other.id !== token.id
      ? `${index+1} · ${token.display} → ${other.display}`
      : `${index+1} · ${token.display}`;
  });

  return <>
    <section className={styles.section}>
      <div className={styles.sectionHead}>
        <h3>末位置基线得分</h3>
        <span>{result.metric === 'logit_diff' ? '目标 Logit − 干扰 Logit' : '目标 Logit'}</span>
      </div>
      <div className={styles.metrics}>
        <div className={styles.metric}><small>原始得分 (Clean)</small>
          <strong title={String(result.baseline_clean_score)}>{formatNumber(result.baseline_clean_score)}</strong>
        </div>
        <div className={styles.metric}><small>对照得分 (Corrupted)</small>
          <strong title={String(result.baseline_corrupted_score)}>{formatNumber(result.baseline_corrupted_score)}</strong>
        </div>
        <div className={styles.metric}><small>目标词元</small><strong>{result.target_token.display}</strong><small>ID {result.target_token.id}</small></div>
        {result.metric==='logit_diff' && <div className={styles.metric}><small>干扰词元</small><strong>{result.contrast_token?.display ?? '未提供解码文本'}</strong><small>ID {result.contrast_token_id}</small></div>}
      </div>
      <details className={styles.formulas}>
        <summary>怎样读修补前后的差值？</summary>
        <KatexFormula latex={result.metric==='logit_diff'
          ? String.raw`S=z_t-z_c,\quad \Delta S=S_{\rm patched}-S_{\rm corrupted}`
          : String.raw`S=z_t,\quad \Delta S=S_{\rm patched}-S_{\rm corrupted}`}/>
        <p>目标 t 是原句末位置的首选。{result.metric==='logit_diff' && '干扰词 c 是对照句里除目标外分数最高的候选。'}用原句的一处中间结果替换对照句里的对应部分，重新预测。正值表示所选得分增加，负值表示得分下降。</p>
      </details>
    </section>
    <section className={styles.section}>
      <div className={styles.sectionHead}><h3>注意力头因果影响</h3><EffectLegend /></div>
      <p>每个格子替换一个注意力头在所有位置的输出，显示修补后的得分减去对照得分。</p>
      <EffectMatrix rows={result.head_effects} label="逐层替换单个注意力头后得分的变化" />
    </section>
    <section className={styles.section}>
      <h3>前馈层因果影响 <small>MLP</small></h3>
      <InterpChart option={mlpChart} height={Math.max(145, 48 + 24 * Math.min(16, result.mlp_effects.length))}
        label="逐层替换前馈网络输出后得分的变化" />
    </section>
    <section className={styles.section}>
      <div className={styles.sectionHead}><h3>残差流按位置修补 <small>Residual Stream</small></h3><span>词元变化按原始 → 对照排列</span></div>
      <EffectMatrix rows={result.residual_effects} tokenColumns={tokenColumns} label="逐层替换单个词元的残差向量后得分的变化" />
    </section>
  </>;
}

export function ActivationPatchingPanel({ modelId, promptText, addBos }: PanelProps) {
  const [clean, setClean] = useState(promptText);
  const [corrupted, setCorrupted] = useState('我爱音乐');
  const [metric, setMetric] = useState<ActivationPatchingResult['metric']>('logit_diff');
  const { result, busy, error, run, changed } = useExperiment<ActivationPatchingResult>([clean,corrupted,metric]);
  const device = useAppStore(state => state.models.find(model => model.model_id === modelId)?.device);
  const deviceName = device?.startsWith('cuda') ? ' GPU ' : device?.startsWith('cpu') ? ' CPU ' : '';
  const hintId = useId();

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!clean.length || !corrupted.length || busy) return;
    void run(() => extendedApi.activationPatching({
      model_id: modelId, clean_text: clean, corrupted_text: corrupted, metric, add_bos: addBos,
    }));
  }

  return <>
    <form className={styles.controls} onSubmit={submit}>
      <label className={styles.field}>原始提示词 (Clean)
        <input required aria-describedby={hintId} value={clean} onChange={event => setClean(event.target.value)} />
      </label>
      <label className={styles.field}>对照提示词 (Corrupted)
        <input required aria-describedby={hintId} value={corrupted} onChange={event => setCorrupted(event.target.value)} />
      </label>
      <label className={styles.field}>评分指标
        <select value={metric} onChange={event => setMetric(event.target.value as ActivationPatchingResult['metric'])}>
          <option value="logit_diff">目标与干扰词 Logit 差 (logit_diff)</option>
          <option value="logit">目标词 Logit (logit)</option>
        </select>
      </label>
      <button type="submit" className={styles.run} disabled={busy || !clean.length || !corrupted.length}>
        {`运行${deviceName}因果修补`}
      </button>
    </form>
    {result||busy||error||changed ? <p id={hintId} className={styles.toolbar}>两句话分词后的长度需要相同。</p>
      : <ExperimentPlan kind="patch" id={hintId}/>}
    {!busy && changed && <ChangedSettings/>}
    {error && <p className={styles.error} role="alert">{error}</p>}
    {busy && <p role="status">正在逐层修补注意力头、前馈层和各词元的残差流…</p>}
    {result && <PatchingResult result={result} />}
  </>;
}
