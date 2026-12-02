import type { ReactNode } from 'react';
import type { LucideIcon } from 'lucide-react';
import styles from './AdvancedHeading.module.css';

export function AdvancedHeading({ title, subtitle, illustration, icon: Icon, children }: {
  title: string;
  subtitle?: string;
  illustration?: string;
  icon: LucideIcon;
  children?: ReactNode;
}) {
  return <div className={styles.heading} data-has-art={illustration ? true : undefined}>
    <span className={styles.symbol}><Icon size={23} strokeWidth={1.7} aria-hidden="true" /></span>
    <div className={styles.copy}>
      <h1>{title}</h1>
      {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
      {children && <div className={styles.detail}>{children}</div>}
    </div>
    {illustration ? (
      <div className={styles.art} aria-hidden="true">
        <img src={illustration} alt="" decoding="async" />
      </div>
    ) : (
      <div className={styles.plates} aria-hidden="true"><i /><i /><i /></div>
    )}
  </div>;
}
