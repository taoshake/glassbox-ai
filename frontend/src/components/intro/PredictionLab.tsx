import { useState } from 'react';
import { ArrowRight, ArrowDown, Check, Play, RotateCcw } from 'lucide-react';
import { seasonPrompt, startSeasonExperiment, useSeasonExperiment, type Baseline } from '../common/seasonExperiment';
import { exactScalar } from '../common/ScalarFormat';
import { KatexFormula } from '../common/KatexFormula';
import { largestChange, percent, probabilityRank } from './lessonData';
import { VectorPair } from './TokenLab';
import styles from './FirstLesson.module.css';

export function PredictionLab({baseline}: {baseline:Baseline}) {
  const {before,target}=baseline;
  const candidates = before.trace.next_token.top_candidates.slice(0,3);
  if (!candidates.some(item=>item.id===target.id)) {
    candidates.push({...target,prob:before.targetProbability});
  }
  const [pick,setPick]=useState<number>();
  const values=before.rawProbabilities;
  const biggest=Math.max(...candidates.map(item=>values[item.id]));
  const chosen=candidates.find(item=>item.id===pick);
  return <>
    <p className={styles.lead}>模型用最后一个位置的向量，给词表里的 {values.length.toLocaleString('zh-CN')} 个候选打分。分数越高，接在后面的概率越大。</p>
    <div className={styles.demo}>
      <p className={styles.question}>这次我们约定选概率最高的词元。你能从图里找出它吗？</p>
      <div className={styles.ranking}>
        {candidates.map(item=><button key={item.id} onClick={()=>setPick(item.id)}
          aria-pressed={item.id===pick} title={'完整概率 '+exactScalar(values[item.id])}>
          <strong>{item.display==='，'?'逗号「，」':item.display}</strong>
          <span><i style={{width:(biggest ? 100*values[item.id]/biggest : 0)+'%'}}/></span>
          <b>{percent(values[item.id])}</b>
        </button>)}
      </div>
      <small>只展示前三名与原文答案。蓝条按最高概率缩放，整个词表的概率合计为 100%。</small>
      <div className={styles.feedback} role="status">
        {chosen ? (values[chosen.id]===biggest
          ? `找到了！「${chosen.display}」排第一，概率为 ${percent(values[chosen.id])}。其余概率分散在其他候选上。`
          : `「${chosen.display}」占 ${percent(values[chosen.id])}。再看看哪根蓝条最长。`)
          : '点一行，试试自己能不能替模型做出这次选择。'}
      </div>
      <details className={styles.calc}>
        <summary>分数怎样换成概率？</summary>
        <div className={styles.math}>
          <KatexFormula latex={String.raw`p_v=\frac{\exp(L_v)}{\sum_j \exp(L_j)}`}/>
          L 是候选分数。先对每个分数取指数，使结果为正，再用候选 v 的这一项除以全词表的总和。这一步叫 Softmax。
          和上一页的注意力相比，这里分配份额的对象换成了词表里的候选。
        </div>
      </details>
    </div>
    <p className={styles.insight}><Check size={18}/><span>「{target.display}」排第 {probabilityRank(values,target.id).toLocaleString('zh-CN')} 名。在前面做的计算叫作<b>推理</b>，它用已有的数字给出预测。</span></p>
  </>;
}

export function TrainingLab({baseline}: {baseline:Baseline}) {
  const {before,corpus,target}=baseline;
  const {result,busy,message,completedSteps,error}=useSeasonExperiment();
  const [answer,setAnswer]=useState<'ask'|'learn'>();
  const after=result?.after;
  const examples = [{label:'训练前',observation:before},...(after?[{label:'训练 100 步后',observation:after}]:[])];
  return <>
    <p className={styles.lead}>用「{corpus}」训练课堂专用的小模型。前后都用「{seasonPrompt}」来考它。</p>
    {!after && <div className={styles.demo}>
      <p className={styles.question}>哪种做法会改变模型里的数字？</p>
      <div className={styles.options}>
        <button disabled={busy} aria-pressed={answer==='ask'} onClick={()=>setAnswer('ask')}>用同一句话再问一遍</button>
        <button disabled={busy} aria-pressed={answer==='learn'} onClick={()=>setAnswer('learn')}>对照原文，按错误调整</button>
      </div>
      <div className={styles.feedback} role="status">
        {answer==='ask' && '再问一次只会做推理。就算有时抽到不同的字，模型里存的数字也没有被修改。试试对照原文。'}
        {answer==='learn' && '选对了。给原文答案的概率越低，损失越大。模型会计算每个权重对损失的影响，这叫梯度。优化器据此调整权重。'}
        {!answer && '先选一个做法，看看它能不能让模型学会接龙。'}
      </div>
      {(answer==='learn' || busy || error) && <div className={styles.cycle}>
        <span>预测下一个词元</span><ArrowRight size={16}/><span>对照答案算损失</span>
        <ArrowRight size={16}/><span>反向计算梯度</span><ArrowRight size={16}/><span>微调权重</span>
      </div>}
      {(answer==='learn' || busy || error) && <div className={styles.trainingAction}>
        {busy ? <><progress value={completedSteps} max={100}/><span role="status">{message}</span></> :
          <button className="primary" onClick={()=>void startSeasonExperiment()}>
            {error ? <RotateCcw size={16}/> : <Play size={16}/>}{error?'重试训练':'让小模型练习 100 步'}
          </button>}
      </div>}
      {error && <p role="alert">{error}</p>}
    </div>}
    {after && <div className={styles.demo}>
      <p className={styles.question}>这一次，模型给「{target.display}」多少概率？</p>
      <div className={styles.compare} aria-live="polite">
        {examples.map(({label,observation})=><div key={label}>
          <small>{label}</small>
          <strong title={exactScalar(observation.targetProbability)}>{percent(observation.targetProbability)}</strong>
          <div className={styles.probability}><i style={{width:observation.targetProbability*100+'%'}}/></div>
          <span>最看好「{observation.prediction}」</span>
        </div>)}
      </div>
      <ArrowDown className={styles.down} size={18}/>
      <strong>训练改变了什么？看嵌入表里「{target.display}」这一行</strong>
      <VectorPair first={before.weightRow} second={after.weightRow} labels={['训练前','训练后']}
        initial={largestChange(before.weightRow,after.weightRow)}/>
      <details className={styles.calc}>
        <summary>为什么概率越高，损失越小？</summary>
        <div className={styles.math}>
          <KatexFormula latex={String.raw`\ell=-\ln p(\mathrm{target})`}/>
          p 是正确词元在整个词表中的概率，ln 是自然对数。p 越接近 1，取负对数得到的损失就越接近 0。
          这里只看预测「{target.display}」这一个位置。训练时还会对一批样本的多个位置求平均。
        </div>
      </details>
    </div>}
    {after && <p className={styles.insight}><Check size={18}/><span>同一句话，训练后「{target.display}」的概率{after.targetProbability>before.targetProbability?'升高了':after.targetProbability<before.targetProbability?'降低了':'没有变化'}。这次训练调整了许多权重，图里只展示其中一行。模型只练过这段短文，换一段话还要再试。</span></p>}
  </>;
}
