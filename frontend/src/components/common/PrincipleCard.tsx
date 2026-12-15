import { useId, useState, type ReactNode } from 'react';
import { BookOpen, ChevronDown, Eye, HelpCircle, Lightbulb, Play, Sigma } from 'lucide-react';
import type { PrincipleGuide, SectionGuide } from '../../content/principleGuides';
import { KatexFormula } from './KatexFormula';
import styles from './PrincipleCard.module.css';

export function PrincipleCard({guide, example, onAnimate, defaultExpanded=false}: {
  guide: PrincipleGuide;
  example?: ReactNode;
  onAnimate?: () => void;
  defaultExpanded?: boolean;
}) {
  const [mode,setMode]=useState<'read'|'math'|'example'|null>(defaultExpanded?'read':null);
  const [exampleVisited,setExampleVisited]=useState(false);
  const panel=useId();
  const active=mode==='example' && !example ? null : mode;
  return <section className={styles.card} aria-label="原理解读">
    <strong className={styles.badge}>{guide.badge}</strong>
    <div className={styles.top} role="group" aria-label="讲解方式">
      <button type="button" aria-controls={panel} aria-expanded={active==='read'}
        onClick={()=>setMode(active==='read'?null:'read')}><Eye size={14}/>读图</button>
      <button type="button" aria-controls={panel} aria-expanded={active==='math'}
        onClick={()=>setMode(active==='math'?null:'math')}><Sigma size={14}/>公式</button>
      {example && <button type="button" aria-controls={panel} aria-expanded={active==='example'}
        onClick={()=>{setExampleVisited(true); setMode(active==='example'?null:'example');}}>代入数字</button>}
    </div>
    {!active && <p className={styles.summary}>{guide.summary}</p>}
    <div id={panel} hidden={!active}>
      {active==='read' && <div className={styles.more}>
        <div className={styles.row}><strong><Eye size={13}/>在图里看什么</strong>{guide.watch}</div>
        <div className={styles.row}><strong><HelpCircle size={13}/>为什么这样算</strong>{guide.why}</div>
        <div className={styles.analogy}><Lightbulb size={14}/><span>{guide.analogy}</span></div>
      </div>}
      {active==='math' && <div className={styles.more}>
        {guide.equations.map(({latex,reading})=><div key={latex} className={styles.equation}>
          <KatexFormula latex={latex}/><div>{reading}</div>
        </div>)}
      </div>}
      {exampleVisited && example && <div hidden={active!=='example'}>{example}</div>}
      {onAnimate && (active==='math'||active==='example')&&<button type="button" className={styles.animate} onClick={onAnimate}>
        <Play size={13}/>在三维画布中演算
      </button>}
    </div>
  </section>;
}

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
