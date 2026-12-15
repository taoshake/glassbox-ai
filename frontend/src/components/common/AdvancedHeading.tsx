import { useId, useState, type ReactNode } from 'react';
import { BookOpen, ChevronDown, type LucideIcon } from 'lucide-react';
import type { SectionGuide } from '../../content/principleGuides';
import styles from './AdvancedHeading.module.css';

export function AdvancedHeading({ title, subtitle, illustration, icon: Icon, children, guide }: {
  title: string;
  subtitle?: string;
  illustration?: string;
  icon: LucideIcon;
  children?: ReactNode;
  guide?: SectionGuide;
}) {
  const [expanded, setExpanded] = useState(false);
  const guideId = useId();
  return <header className={styles.heading}>
    <div className={styles.intro}>
      <div className={styles.title}>
        <Icon size={22} strokeWidth={1.9} aria-hidden="true" />
        <h1>{title}</h1>
        {children && <span className={styles.detail}>{children}</span>}
        {guide && <button className={styles.guideToggle} aria-controls={guideId}
          aria-expanded={expanded} onClick={() => setExpanded(!expanded)} type="button">
          <BookOpen size={14} aria-hidden="true" />读图指南<ChevronDown size={13} aria-hidden="true" />
        </button>}
      </div>
      {subtitle && <p>{subtitle}</p>}
      {illustration && <img className={styles.art} src={illustration} alt="" decoding="async" />}
    </div>
    {guide && <section hidden={!expanded} id={guideId} aria-label={guide.title} className={styles.guide}>
      <p>{guide.lead}</p>
      <dl>{guide.points.map(point => <div key={point.label}>
        <dt>{point.label}</dt><dd>{point.text}</dd>
      </div>)}</dl>
    </section>}
  </header>;
}
