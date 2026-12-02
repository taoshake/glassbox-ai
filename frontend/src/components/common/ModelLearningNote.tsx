import { lazy, Suspense, useRef, useState } from 'react';
import { CheckCircle2, FlaskConical, Shuffle, X } from 'lucide-react';
import type { WeightState } from '../../types/api';
import styles from './SeasonComparison.module.css';

const SeasonComparison = lazy(() => import('./SeasonComparison'));

export function weightLabel(state?: WeightState & { surgery_edited?: boolean }) {
  if (state?.surgery_edited) return '干预后的推理记录';
  if (state?.training_steps != null && state.training_steps > 0) return `已在本程序训练 ${state.training_steps} 步${state.trained_corpus ? `（${state.trained_corpus}）` : ''}`;
  if (state?.weight_origin === 'random' && state.training_steps === 0) return '未训练 · 随机权重';
  if (state?.weight_origin === 'checkpoint') return '已载入权重文件';
  return '训练历史未记录';
}

export function ModelLearningNote({ state }: { state?: WeightState & {surgery_edited?: boolean} }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [visited, setVisited] = useState(false);
  const initial = state?.weight_origin === 'random' && state.training_steps === 0 && !state.surgery_edited;
  const trained = (state?.training_steps ?? 0) > 0;
  const Icon = trained ? CheckCircle2 : Shuffle;
  const label = weightLabel(state);
  const explanation = initial ? '这个小模型还没从文本学过接龙规律，所以接出来的话可能读不通。'
    : state?.surgery_edited ? '这次预测使用了实验中修改过的权重或中间数值。'
    : state?.training_steps ? '这里展示的是模型用当时的权重作出的预测。'
    : state?.weight_origin === 'checkpoint' ? '权重文件加载前的训练步数未知。'
    : '随机初始化的小模型还没学过接龙规律，续写可能读不通。这份旧记录没有保存权重来源。';
  return <>
    <div className={styles.notice} data-tone={trained ? 'trained' : undefined}>
      <div><strong><Icon size={14} />{label}{trained && state?.surgery_edited && state.trained_corpus && `（${state.trained_corpus}）`}</strong><span>{explanation}</span></div>
      <button onClick={() => { setVisited(true); dialog.current?.showModal(); }}>
        <FlaskConical size={15} />对比未训练与训练 100 步
      </button>
    </div>
    <dialog ref={dialog} className={styles.dialog} aria-labelledby="season-lesson-title">
      <header><h2 id="season-lesson-title">同一句话，训练 100 步会改变什么？</h2>
        <button aria-label="关闭训练对比" onClick={() => dialog.current?.close()}><X size={18} /></button></header>
      {visited && <Suspense fallback={<p role="status">正在打开实验…</p>}>
        <SeasonComparison close={() => dialog.current?.close()} />
      </Suspense>}
    </dialog>
  </>;
}
