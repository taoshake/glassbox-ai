import { Layers3, Rows3, Waypoints } from 'lucide-react';
import { useAppStore } from '../../store/useAppStore';
import glassTensor from '../../assets/illustrations/optical-path.png';
import gradientValley from '../../assets/illustrations/training-surface.png';
import styles from './LessonHero.module.css';

const chapters = {
  inference: {
    title: '模型怎么',
    emphasis: '接着写',
    description: '把句子拆成词元，逐层追踪向量的变化。',
    image: glassTensor,
  },
  training: {
    title: '模型怎样从',
    emphasis: '错误中学习',
    description: '先预测，再对照原文。沿着梯度回到每一层，看哪些权重发生了变化。',
    image: gradientValley,
  },
};

export function LessonHero({ chapter }: { chapter: keyof typeof chapters }) {
  const model = useAppStore(state => state.models.find(item => item.model_id === state.activeModelId));
  const lesson = chapters[chapter];
  const facts = [
    { label: '模型层', value: model?.config.num_hidden_layers, icon: Layers3 },
    { label: '隐藏维度', value: model?.config.hidden_size, icon: Rows3 },
    { label: '注意力头', value: model?.config.num_attention_heads, icon: Waypoints },
  ].filter(fact => typeof fact.value === 'number');
  return <div className={styles.hero} data-chapter={chapter}>
    <div className={styles.copy}>
      <h1 id={chapter + '-title'}>{lesson.title}<em>{lesson.emphasis}</em>？</h1>
      <p>{lesson.description}</p>
      {facts.length > 0 && <dl className={styles.facts} aria-label="当前模型结构">
        {facts.map(({ label, value, icon: Icon }) => <div key={label}>
          <dt><Icon size={13} aria-hidden="true" />{label}</dt><dd>{String(value)}</dd>
        </div>)}
      </dl>}
    </div>
    <div className={styles.art} aria-hidden="true">
      <img src={lesson.image} alt="" decoding="async" />
    </div>
  </div>;
}
