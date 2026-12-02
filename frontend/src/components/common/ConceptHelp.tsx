import { useId, useState } from 'react';
import styles from './ConceptHelp.module.css';

export function ConceptHelp({ label, children }: { label: string; children: string }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  return <span className={styles.help}>
    <button type="button" title={children} aria-label={label} aria-expanded={open} aria-controls={id}
      onClick={() => setOpen(value => !value)} onKeyDown={event => {
        if (event.key === 'Escape') setOpen(false);
      }}>?</button>
    <span hidden={!open} id={id} className={styles.note}>{children}</span>
  </span>;
}
