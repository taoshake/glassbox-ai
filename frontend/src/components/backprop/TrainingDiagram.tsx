import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Play } from 'lucide-react';
import type { BackwardTraceSummary } from '../../types/extended';
import { GraphBreadcrumbs, LessonGraph } from '../common/LessonGraph';
import { AdamWInspector } from './AdamWInspector';
import { LossOverview, TapeOperation } from './TrainingReadouts';
import { buildTrainingGraph, trainingPath, type TrainingNode } from './trainingGraph';
import { TrainingLayerNetwork } from './TrainingLayerNetwork';
import styles from './Backward.module.css';

function modulePaths(stage: TrainingNode | undefined) {
  if (stage?.id !== 'forward' && stage?.id !== 'backward') return [];
  return (stage.children ?? []).flatMap(node => node.children
    ? node.children.map(module => [stage.id, node.id, module.id])
    : [[stage.id, node.id]]);
}

export function TrainingDiagram({ active, result, formId, busy, canRun, writeBack }: {
  active: boolean; result?: BackwardTraceSummary; formId: string; busy: boolean; canRun: boolean; writeBack: boolean;
}) {
  const root = useMemo(() => buildTrainingGraph(result), [result]);
  const [location, setLocation] = useState<string[]>([]);
  const [lastChild, setLastChild] = useState<string>();
  const [parameter, setParameter] = useState<string>();
  const [selectedToken, setTokenIndex] = useState<number>();
  const length = result?.tokens.length ?? 0;
  // With next-token training the final position has no target of its own.
  const tokenIndex = Math.max(0, Math.min(length - 1, selectedToken ?? Math.min(2, length - 2)));
  const graphRoot = useRef<HTMLDivElement>(null);
  const focusPage = useRef(false);
  const path = trainingPath(root, location);
  const current = path.at(-1)!;
  const go = (ids: string[], selected?: string) => {
    focusPage.current = true;
    setLocation(ids);
    setLastChild(selected);
  };
  useLayoutEffect(() => {
    if (!focusPage.current) return;
    focusPage.current = false;
    const heading = graphRoot.current?.querySelector<HTMLElement>('h2');
    if (!heading || heading.closest('[hidden]')) return;
    heading.focus({ preventScroll: true });
    const bounds = heading.getBoundingClientRect();
    if (bounds.bottom < 0 || bounds.top >= window.innerHeight) heading.scrollIntoView({ block: 'nearest' });
  }, [location]);
  if (!active) return null;
  const crumbs = path.map((node, index) => ({
    label: node.label, onClick: index === path.length - 1 ? undefined
      : () => go(path.slice(1, index + 1).map(item => item.id), path[index + 1].id),
  }));
  const openNode = (id: string) => go([...path.slice(1).map(node => node.id), id]);
  const update = (name: string) => {
    setParameter(name);
    go(['update', 'apply']);
  };
  const direction = path[1]?.id;
  if (result && (direction === 'forward' || direction === 'backward') &&
      current.children?.length && current.children[0].readout?.kind === 'module' &&
      current.children[0].readout.op.layer_idx !== null && path.length === 3) {
    return <div ref={graphRoot} className={styles.graphHost}><TrainingLayerNetwork
      key={[result.backward_id, direction, current.id].join('/')} group={current} result={result}
      direction={direction} tokenIndex={tokenIndex} setTokenIndex={setTokenIndex}
      initialModule={lastChild} openModule={openNode} crumbs={crumbs} /></div>;
  }
  if (current.children) return <div ref={graphRoot} className={styles.graphHost}><LessonGraph
    title={current.label} description={current.explanation} crumbs={crumbs}
    nodes={current.children.map(node => ({
      id: node.id, label: node.label, detail: node.detail, icon: node.icon, tone: node.tone,
      expandable: !!node.children,
      preview: node.children && { nodes: node.children.map(child => child.id), edges: node.edges ?? [] },
    }))}
    edges={current.edges ?? []} onOpen={openNode} selectedId={lastChild}
  /></div>;

  const readout = current.readout;
  const tape = modulePaths(path[1]);
  const index = tape.findIndex(ids => ids.at(-1) === current.id);
  return <div ref={graphRoot} className={styles.stack} role="region" aria-label={current.label}>
    <GraphBreadcrumbs items={crumbs} />
    <div className={styles.leafHeading}>
      <h2 tabIndex={-1}>{current.label}</h2>
      <p>{current.explanation}</p>
    </div>
    {!result && <div className={styles.pendingData}>
      <p>运行一步训练，即可查看这句话在这里产生的数值。</p>
      <button type="submit" form={formId} className={writeBack ? styles.writeButton : 'primary'} disabled={!canRun || busy}>
        <Play size={14} />{busy ? '正在训练…' : writeBack ? '运行训练并写回模型' : '运行一步训练'}
      </button>
    </div>}
    {result && !readout && <p role="status">这次记录没有包含此处的张量。</p>}
    {result && readout?.kind === 'module' && <TapeOperation key={result.backward_id + current.id}
      result={result} op={readout.op} direction={readout.direction} startSide={readout.side}
      tokenIndex={Math.min(tokenIndex, Math.max(0, result.tokens.length - 1))} setTokenIndex={setTokenIndex} showUpdate={update} />}
    {result && readout?.kind === 'loss' && <LossOverview result={result} field={readout.field} tokenIndex={tokenIndex} onSelect={setTokenIndex}/>}
    {result && readout?.kind === 'optimizer' && <AdamWInspector key={result.backward_id + current.id}
      result={result} name={parameter} onSelect={setParameter} field={readout.field} />}
    {result && index >= 0 && <div className={styles.opNavigation} aria-label="浏览本次记录的模块">
      <button disabled={index === 0} onClick={() => go(tape[index - 1])}><ChevronLeft size={14} />上一个模块</button>
      <button disabled={index + 1 === tape.length} onClick={() => go(tape[index + 1])}>下一个模块<ChevronRight size={14} /></button>
    </div>}
  </div>;
}
