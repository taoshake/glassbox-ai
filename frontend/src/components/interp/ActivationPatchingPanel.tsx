import { useId, useMemo, useState, type FormEvent } from 'react';
import { extendedApi } from '../../api/extended';
import { useAppStore } from '../../store/useAppStore';
import type { ActivationPatchingResult } from '../../types/extended';
import { EffectLegend, EffectMatrix } from './EffectMatrix';
import { signedBars } from './causal';
import { formatNumber, InterpChart, styles, useExperiment, type PanelProps } from './shared';

function PatchingResult({ result }: { result: ActivationPatchingResult }) {
  const mlpChart = useMemo(() => signedBars(result.mlp_effects.map((value, index) => ({
    label: `第 ${index + 1} 层 · 前馈网络`, value,
  })), '修补后的得分变化'), [result.mlp_effects]);
  const tokenColumns = result.clean_tokens.map((token, index) => {
    const other = result.corrupted_tokens[index];
    return other && other.id !== token.id
      ? `${index} · ${token.display} → ${other.display}`
      : `${index} · ${token.display}`;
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
        <div className={styles.metric}><small>干扰词元</small><strong>{result.contrast_token?.display ?? '未提供解码文本'}</strong><small>ID {result.contrast_token_id}</small></div>
      </div>
    </section>
    <section className={styles.section}>
      <div className={styles.sectionHead}><h3>注意力头因果影响</h3><EffectLegend /></div>
      <p>用原始输入的激活修补对照输入。每个数值等于该次修补得分减去对照基线得分。</p>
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
  const { result, busy, error, run } = useExperiment<ActivationPatchingResult>();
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
    <p id={hintId} className={result || busy || error ? styles.toolbar : styles.empty}>两段提示词的词元数须相同，以便逐位置替换激活。</p>
    {error && <p className={styles.error} role="alert">{error}</p>}
    {busy && <p role="status">正在逐层修补注意力头、前馈层和各词元的残差流…</p>}
    {result && <PatchingResult result={result} />}
  </>;
}
