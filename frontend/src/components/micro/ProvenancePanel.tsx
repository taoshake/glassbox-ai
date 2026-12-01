import type { OpRecord, ProvenanceResult } from '../../types/api';
import { ElementwiseMicroscope } from './ElementwiseMicroscope';
import { LookupMicroscope } from './LookupMicroscope';
import { MatmulMicroscope } from './MatmulMicroscope';
import { MoeRouteMicroscope } from './MoeRouteMicroscope';
import { RmsNormMicroscope } from './RmsNormMicroscope';
import { RopeMicroscope } from './RopeMicroscope';
import { SoftmaxMicroscope } from './SoftmaxMicroscope';
import { formatProvenance } from './provenanceFormat';
import styles from './Microscope.module.css';

export function ProvenancePanel({ result, op }: { result: ProvenanceResult; op: OpRecord }) {
  const summary = formatProvenance(result);
  let view;
  switch (result.kind) {
    case 'matmul': view = <MatmulMicroscope result={result} />; break;
    case 'rmsnorm': view = <RmsNormMicroscope result={result} />; break;
    case 'rope': view = <RopeMicroscope result={result} />; break;
    case 'softmax': view = <SoftmaxMicroscope result={result} />; break;
    case 'elementwise': view = <ElementwiseMicroscope result={result} />; break;
    case 'lookup': view = <LookupMicroscope result={result} op={op} />; break;
    case 'moe_route': view = <MoeRouteMicroscope result={result} />; break;
  }
  return <section className={`panel ${styles.panel}`} aria-label="标量微计算器显微镜">
    <h2>{summary.title}</h2>
    <p>{op.display_name} · 输出槽 <code>{result.output_slot} [{result.output_coord.join(', ')}]</code> · {summary.location}</p>
    <div className={styles.summary}>
      <span>真实值 <code>{summary.output}</code></span>
      <span>重构值 <code>{summary.reconstructed}</code></span>
      <span className={styles.error}>|重构值 − 真实值| = <code>{summary.error}</code></span>
    </div>
    <code className={styles.formula}>{summary.formula}</code>
    {view}
  </section>;
}
