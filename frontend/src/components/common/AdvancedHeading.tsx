import type { ReactNode } from 'react';
import type { LucideIcon } from 'lucide-react';
import styles from './AdvancedHeading.module.css';

export function AdvancedHeading({ title, icon: Icon, children }: {
  title: string; icon: LucideIcon; children?: ReactNode;
}) {
  return <div className={styles.heading}>
    <span className={styles.symbol}><Icon size={24} strokeWidth={1.65} aria-hidden="true" /></span>
    <div className={styles.copy}><h1>{title}</h1>{children && <div className={styles.detail}>{children}</div>}</div>
    <div className={styles.plates} aria-hidden="true"><i /><i /><i /></div>
  </div>;
}
