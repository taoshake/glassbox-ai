import { ExperimentPlan } from './ExperimentPlan';
import { useMemo, useState, type FormEvent } from 'react';
import { extendedApi } from '../../api/extended';
import { KatexFormula } from '../common/KatexFormula';
import type { DLAResult } from '../../types/extended';
import { EffectLegend, EffectMatrix } from './EffectMatrix';
import { contributionLabel, headContributions, signedBars, sortContributions, sumContributions, type ContributionOrder } from './causal';
import { ChangedSettings, formatNumber, InterpChart, styles, useExperiment, type PanelProps } from './shared';

interface AttributionRun {
  response: DLAResult;
  tokenIndex: number;
}

function AttributionResult({ response, tokenIndex }: AttributionRun) {
  const [order, setOrder] = useState<ContributionOrder>('layer');
  const { components, tokens, target_token: target } = response;
  const chart = useMemo(() => {
    const entries = sortContributions(components, order).map(component => ({
      label: contributionLabel(component), value: component.contribution,
    }));
    return signedBars(entries, 'Logit 贡献');
  }, [components, order]);
  const heads = useMemo(() => headContributions(components), [components]);
  const recomputedSum = useMemo(() => sumContributions(components), [components]);
  const position = tokenIndex < 0 ? tokens.length + tokenIndex : tokenIndex;

  return <>
    <section className={styles.section}>
      <div className={styles.sectionHead}>
        <h3>哪些部分改变了目标词的分数？</h3>
        <span>第 {position+1} 个输入词元 · {tokens[position]?.display}</span>
      </div>
      <div className={styles.metrics}>
        <div className={styles.metric}><small>目标词元</small><strong>{target.display}</strong><small>ID {target.id}</small></div>
        <div className={styles.metric}><small>原始分数（Logit）</small>
          <strong title={String(response.actual_logit)}>{formatNumber(response.actual_logit)}</strong>
        </div>
        <div className={styles.metric}><small>组件贡献之和</small>
          <strong title={String(response.sum_of_components)}>{formatNumber(response.sum_of_components)}</strong>
          <small title={String(recomputedSum)}>{components.length} 项逐项复算 {formatNumber(recomputedSum)}</small>
        </div>
        <div className={styles.metric}><small>两者相差多少</small>
          <strong title={String(response.reconstruction_error)}>{formatNumber(response.reconstruction_error)}</strong>
        </div>
      </div>
      <details className={styles.formulas}>
        <summary>各部分的分数为什么可以相加？</summary>
        <KatexFormula latex={String.raw`h=\sum_j h_j,\quad r=\sqrt{\operatorname{mean}(h^2)+\varepsilon}`}/>
        <KatexFormula latex={String.raw`c_j=h_j^\top\frac{w_t\odot\gamma}{r},\quad z_t=\sum_j c_j`}/>
        <p>最终向量 h 由词嵌入、各头经过输出投影的结果和各层前馈输出相加得到。用同一次计算的归一化尺度 r、缩放权重 γ 和目标词的词表权重 w 逐项算出贡献 c。相加可还原目标分数 z，微小差异来自浮点运算。</p>
      </details>
      <p className={styles.legendText}>正值把「{target.display}」的分数推高，负值把它拉低。要观察移除某个头后整台模型会怎样变化，可到参数手术台做消融实验。</p>
    </section>
    <section className={styles.section}>
      <div className={styles.sectionHead}>
        <h3>组件对目标 Logit 的贡献</h3>
        <label className={styles.toolbar}>显示顺序
          <select value={order} onChange={event => setOrder(event.target.value as ContributionOrder)}>
            <option value="layer">按网络层顺序</option><option value="magnitude">按贡献绝对值降序</option>
          </select>
        </label>
      </div>
      <InterpChart option={chart} height={Math.max(160, 48 + 24 * Math.min(16, components.length))} label="词嵌入、各注意力头和前馈层对目标 Logit 的正负贡献" />
    </section>
    <section className={styles.section}>
      <div className={styles.sectionHead}><h3>注意力头贡献矩阵</h3><EffectLegend /></div>
      <EffectMatrix rows={heads} label="各层各注意力头的 Logit 贡献" />
    </section>
  </>;
}

export function DlaPanel({ modelId, promptText, addBos }: PanelProps) {
  const [text, setText] = useState(promptText);
  const [indexInput, setIndexInput] = useState('-1');
  const [targetInput, setTargetInput] = useState('');
  const { result, busy, error, run, changed } = useExperiment<AttributionRun>([text,indexInput,targetInput]);
  const tokenIndex = Number(indexInput);
  const targetId = targetInput === '' ? null : Number(targetInput);
  const valid = text.length > 0 && indexInput !== '' && Number.isSafeInteger(tokenIndex)
    && (targetId === null || (Number.isSafeInteger(targetId) && targetId >= 0));

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!valid || busy) return;
    void run(async () => {
      const response = await extendedApi.dla({
        model_id: modelId, text, add_bos: addBos, token_idx: tokenIndex, target_token_id: targetId,
      });
      return { response, tokenIndex };
    });
  }

  return <>
    <form className={styles.controls} onSubmit={submit}>
      <label className={styles.field}>提示词<input required value={text} onChange={event => setText(event.target.value)} /></label>
      <label className={styles.field}>输入索引（0 为首位，−1 为末位）
        <input type="number" step={1} required value={indexInput} onChange={event => setIndexInput(event.target.value)} />
      </label>
      <label className={styles.field}>目标词元 ID
        <input type="number" min={0} step={1} value={targetInput} placeholder="留空选 Top-1"
          onChange={event => setTargetInput(event.target.value)} />
      </label>
      <button type="submit" className={styles.run} disabled={!valid || busy}>计算精确归因</button>
    </form>
    {error && <p className={styles.error} role="alert">{error}</p>}
    {busy && <p role="status">正在分解目标词元的 Logit…</p>}
    {!busy && changed && <ChangedSettings/>}
    {!busy && !result && !error && !changed && <ExperimentPlan kind="dla"/>}
    {result && <AttributionResult {...result} />}
  </>;
}
