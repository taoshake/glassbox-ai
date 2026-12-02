import { Layers3, Rows3, Waypoints } from 'lucide-react';
import { useAppStore } from '../../store/useAppStore';
import glassTensor from '../../assets/illustrations/glass-tensor.jpg';
import gradientValley from '../../assets/illustrations/gradient-valley.jpg';
import styles from './LessonHero.module.css';

const chapters = {
  inference: {
    title: '模型怎样预测下一个词元？',
    description: '每个词元（Token）对应一组数字，叫作向量。先在三维整机中剖开每一层看结构，再逐格追踪这些数字怎样变成下一个词元的预测概率。',
    image: glassTensor,
  },
  training: {
    title: '模型怎样从一次预测中学习？',
    description: '从一句训练文本出发，沿着同一台三维模型依次观察前向预测、交叉熵损失、梯度回传与 AdamW 权重更新。',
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
      <h1 id={chapter + '-title'}>{lesson.title}</h1>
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
