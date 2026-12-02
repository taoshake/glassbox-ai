import { useState } from 'react';
import { BookOpen, ChevronDown, Eye, HelpCircle, Lightbulb, Sparkles } from 'lucide-react';
import type { PrincipleGuide, SectionGuide } from '../../content/principleGuides';
import styles from './PrincipleCard.module.css';

/**
 * 嵌入 3D 侧栏（StructureExplorer / TrainingMachine）的紧凑原理卡片：
 * 默认展示「一句话核心 + 生活类比」，点击可展开「为何需要」「看图重点」与公式直觉，
 * 既讲透底层原理，又不挤压侧栏的操作按钮。
 */
export function PrincipleCard({
  guide,
  defaultExpanded = false,
}: {
  guide: PrincipleGuide;
  defaultExpanded?: boolean;
}) {
  const [expanded, setExpanded] = useState(defaultExpanded);
  return (
    <section className={styles.card} aria-label="原理解读">
      <div className={styles.top}>
        <span className={styles.badge}>
          <Sparkles size={11} aria-hidden="true" />
          {guide.badge}
        </span>
        <button
          type="button"
          className={styles.toggle}
          aria-expanded={expanded}
          onClick={() => setExpanded(value => !value)}
        >
          {expanded ? '收起深入解读' : '展开原理解读'}
          <ChevronDown size={13} className={expanded ? styles.rotated : undefined} aria-hidden="true" />
        </button>
      </div>
      <p className={styles.summary}>{guide.summary}</p>
      <div className={styles.analogy}>
        <Lightbulb size={13} aria-hidden="true" />
        <span>{guide.analogy}</span>
      </div>
      {expanded && (
        <div className={styles.more}>
          <div className={styles.row}>
            <dt><HelpCircle size={12} aria-hidden="true" />为什么需要这一步？</dt>
            <dd>{guide.why}</dd>
          </div>
          <div className={styles.row}>
            <dt><Eye size={12} aria-hidden="true" />在图里看什么？</dt>
            <dd>{guide.watch}</dd>
          </div>
          {guide.formulaHint && (
            <div className={styles.formulaHint}>
              <code>{guide.formulaHint}</code>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

/**
 * 放在各大子页面、连续训练与五大探索工具顶部的横幅式原理导读条：
 * 默认以优雅的折叠条或展开三栏呈现，帮人类读者迅速建立心智模型。
 */
export function SectionPrincipleStrip({
  guide,
  defaultOpen = true,
  illustration,
}: {
  guide: SectionGuide;
  defaultOpen?: boolean;
  illustration?: string;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className={styles.strip} data-open={open || undefined} aria-label={guide.title}>
      <button
        type="button"
        className={styles.stripHead}
        aria-expanded={open}
        onClick={() => setOpen(value => !value)}
      >
        <span className={styles.stripBadge}>
          <BookOpen size={12} aria-hidden="true" />
          {guide.badge}
        </span>
        <strong>{guide.title}</strong>
        <span className={styles.stripLeadPreview}>{!open && guide.lead}</span>
        <span className={styles.stripAction}>
          {open ? '收起' : '展开'}
          <ChevronDown size={14} className={open ? styles.rotated : undefined} aria-hidden="true" />
        </span>
      </button>
      {open && (
        <div className={styles.stripBody} data-has-art={illustration ? true : undefined}>
          <div className={styles.stripContent}>
            <p className={styles.lead}>{guide.lead}</p>
            <div className={styles.points}>
              {guide.points.map(point => (
                <div key={point.label} className={styles.point}>
                  <b>{point.label}</b>
                  <span>{point.text}</span>
                </div>
              ))}
            </div>
          </div>
          {illustration && (
            <div className={styles.stripArt} aria-hidden="true">
              <img src={illustration} alt="" decoding="async" />
            </div>
          )}
        </div>
      )}
    </section>
  );
}
