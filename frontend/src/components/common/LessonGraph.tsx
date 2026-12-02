import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties } from 'react';
import {
  Braces, ChartColumn, ChevronRight, Combine, CornerDownRight, Dices, Expand, GitFork, Grid2X2,
  Layers3, Minus, MousePointer2, Network, Plus, RotateCcw, Route, Table2, Target, Waypoints, type LucideIcon,
} from 'lucide-react';
import { arrangeLesson, type LessonLayout } from './lessonLayout';
import styles from './LessonGraph.module.css';

export interface LessonNode {
  id: string;
  label: string;
  detail?: string;
  icon?: LucideIcon;
  tone?: 'mint' | 'blue' | 'violet' | 'amber';
  expandable?: boolean;
  preview?: { nodes: string[]; edges: LessonEdge[] };
}
export interface LessonEdge { source: string; target: string; kind?: 'residual' }
export interface LessonCrumb { label: string; onClick?: () => void }

// Vector illustrations identify types of operation. The adjacent miniature
// uses the recorded graph itself, independently of these decorative glyphs.
function GlassPlate({ lift = 0, grid = false }: { lift?: number; grid?: boolean }) {
  return <g transform={`translate(0 ${lift})`} strokeLinejoin="round">
    <path d="M8 17 36 30 64 17v4L36 34 8 21Z" fill="var(--node-shade)" stroke="currentColor" />
    <path d="M8 17 36 4 64 17 36 30Z" fill="var(--node-glass)" stroke="currentColor" />
    {grid && <g transform="matrix(1 .465 -1 .465 36 4)" strokeWidth=".9">
      <path d="M0 14h28v7H0Z" fill="var(--node-shade)" stroke="none" />
      <path d="M7 0v28M14 0v28M21 0v28M0 7h28M0 14h28M0 21h28" fill="none" stroke="currentColor" />
    </g>}
    <path d="m10 17 26 12 25-11.6" fill="none" stroke="white" opacity=".85" />
  </g>;
}

function OperationGlyph({ icon: Icon }: { icon: LucideIcon }) {
  let drawing;
  if (Icon === Layers3 || Icon === Table2 || Icon === RotateCcw) {
    drawing = <>{Icon === Layers3 && <GlassPlate lift={19} />}
      <GlassPlate lift={Icon === Table2 ? 11 : 10} /><GlassPlate grid={Icon !== RotateCcw} />
      {Icon === RotateCcw && <path d="M62 47Q37 59 13 42m0 0 2 8m-2-8 10 1"
        fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />}</>;
  } else if (Icon === Grid2X2 || Icon === ChartColumn) {
    drawing = <g stroke="currentColor" strokeLinejoin="round">
      <path d="m24 17 12-7 23 9-13 7ZM24 42l12-7 23 9-13 7Z" fill="var(--node-shade)" strokeDasharray="2 3" />
      {[0, 13].map(offset => <g key={offset} transform={`translate(${offset} ${-offset / 2})`}>
        <path d="m14 12 31 12v27L14 39Z" fill="var(--node-glass)" />
        <path d="m18 18 23 9m-23-2 23 9m-23-2 23 9m-16-20v17m8-14v17" fill="none" opacity=".75" />
        <path d="m14 12 3-2 31 12-3 2" fill="white" />
        <path d="m45 24 3-2v27l-3 2Z" fill="var(--node-shade)" />
      </g>)}
    </g>;
  } else if (Icon === Dices) {
    drawing = <g stroke="currentColor" strokeLinejoin="round">
      <path d="m13 16 22-11 24 11-23 12Z" fill="var(--node-glass)" />
      <path d="m13 16 23 12v23L13 39Z" fill="var(--node-glass)" />
      <path d="m36 28 23-12v23L36 51Z" fill="var(--node-shade)" />
      <g fill="currentColor" stroke="none"><ellipse cx="36" cy="16" rx="3.5" ry="1.8" />
        <ellipse cx="20" cy="26" rx="1.8" ry="2.4" /><ellipse cx="29" cy="39" rx="1.8" ry="2.4" />
        <ellipse cx="41" cy="36" rx="1.7" ry="2.3" /><ellipse cx="48" cy="31" rx="1.7" ry="2.3" />
        <ellipse cx="54" cy="26" rx="1.7" ry="2.3" /></g>
    </g>;
  } else if (Icon === Waypoints || Icon === Network || Icon === Combine) {
    drawing = <g stroke="currentColor" strokeLinejoin="round">
      <path d="m5 35 31-16 31 15-30 16Z" fill="var(--node-glass)" strokeDasharray="2 2" />
      <path d="m13 28 19-17 24 16-19 13Zm19-17 5 29" fill="none" strokeWidth="1.8" />
      {[[13,28],[32,11],[56,27],[37,40]].map(([x,y]) =>
        <g key={x} transform={`translate(${x} ${y})`}>
          <path d="m-5 0 5-3 5 3-5 3Z" fill="white" />
          <path d="m-5 0 5 3 5-3v5l-5 3-5-3Z" fill="var(--node-shade)" />
        </g>)}
    </g>;
  } else if (Icon === Target) {
    drawing = <g stroke="currentColor">
      <g transform="translate(35 28) rotate(-21) scale(.82 1)">
        <ellipse cx="2" cy="2" rx="23" ry="21" fill="var(--node-shade)" />
        <ellipse rx="23" ry="21" fill="var(--node-glass)" />
        <ellipse rx="15" ry="14" fill="white" /><ellipse rx="7" ry="6" fill="var(--node-shade)" />
      </g>
      <path d="m34 28 26-22m-6 0 6 0-1 6" fill="none" strokeWidth="2.4" strokeLinecap="round" />
    </g>;
  }
  return drawing
    ? <svg className={styles.art} viewBox="0 0 72 56" strokeWidth="1.3" aria-hidden="true">{drawing}</svg>
    : <span className={styles.symbol}><Icon size={23} strokeWidth={1.65} aria-hidden="true" /></span>;
}

// A layer has the same thumbnail at every occurrence of its topology. Keep a
// bounded cache keyed by connections, independent of trace IDs and model names.
const miniatures = new Map<string, Promise<LessonLayout>>();
function NodeThumbnail({ graph }: { graph: NonNullable<LessonNode['preview']> }) {
  const links = graph.edges.map(e => [graph.nodes.indexOf(e.source), graph.nodes.indexOf(e.target)]);
  const key = JSON.stringify([graph.nodes.length, links]);
  const [result, setResult] = useState<{ key: string; layout: LessonLayout }>();
  useEffect(() => {
    let active = true;
    let pending = miniatures.get(key);
    if (!pending) {
      const ids = graph.nodes.map((_, i) => String(i));
      const edges = links.map(([a, b]) => ({ source: String(a), target: String(b) }));
      pending = arrangeLesson(ids, edges, 28, 18, false, 340);
      miniatures.set(key, pending);
      if (miniatures.size > 64) miniatures.delete(miniatures.keys().next().value!);
    }
    pending.then(layout => { if (active) setResult({ key, layout }); })
      .catch(() => miniatures.delete(key));
    return () => { active = false; };
  }, [key]);
  if (result?.key !== key) return <GitFork size={13} />;
  const { layout } = result;
  return <svg className={styles.thumbnail} viewBox={`12 12 ${layout.width - 24} ${layout.height - 24}`} aria-hidden="true">
    {layout.paths.map((d, i) => <path key={i} d={d} fill="none" stroke="currentColor" strokeWidth="4" />)}
    {[...layout.positions].map(([id, point]) => <rect key={id} x={point.x} y={point.y}
      width="28" height="18" rx="4" fill="currentColor" />)}
  </svg>;
}

export function GraphBreadcrumbs({ items }: { items: LessonCrumb[] }) {
  if (!items.length) return null;
  return <nav className={styles.crumbs} data-lesson-path={items.length > 1 || undefined} aria-label="图中位置">
    <Route size={15} aria-hidden="true" />
    <ol>{items.map((item, i) => <li key={i}>
      {i > 0 && <ChevronRight size={13} aria-hidden="true" />}
      {item.onClick
        ? <button type="button" onClick={item.onClick}>{item.label}</button>
        : <span aria-current={i === items.length - 1 ? 'location' : undefined}>{item.label}</span>}
    </li>)}</ol>
  </nav>;
}

interface LessonGraphProps {
  title: string;
  description?: string;
  crumbs: LessonCrumb[];
  nodes: LessonNode[];
  edges: LessonEdge[];
  onOpen: (id: string) => void;
  selectedId?: string | null;
}

export function LessonGraph({ title, description, crumbs, nodes, edges, onOpen, selectedId }: LessonGraphProps) {
  const region = useRef<HTMLDivElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const [availableWidth, setAvailableWidth] = useState(0);
  const [availableHeight, setAvailableHeight] = useState(0);
  const [arranged, setArranged] = useState<{ key: string; layout?: LessonLayout }>();
  const [requestedZoom, setRequestedZoom] = useState<{ key: string; scale: number }>();
  const [hover, setHover] = useState<{ key: string; id: string } | null>(null);
  const arrow = useId();
  const headingId = useId();
  const vertical = availableWidth < 640;
  const width = vertical ? 184 : 172;
  const height = vertical ? 126 : 140;
  // Only topology and available space affect layout. Selecting a cell or editing
  // the text in a node must not rearrange the graph or reset its viewport.
  const layoutKey = JSON.stringify([nodes.map(n => n.id), edges.map(e => [e.source, e.target]), width, height,
    !edges.length ? availableWidth : vertical]);
  const pageKey = JSON.stringify(crumbs.map(crumb => crumb.label));
  const lastPage = useRef(pageKey);
  const requestFocus = useRef(false);

  useLayoutEffect(() => {
    const el = region.current;
    if (!el) return;
    function measure() {
      if (!el || el.clientWidth <= 0) return;
      setAvailableWidth(el.clientWidth);
      const heightLimit = Number.parseFloat(getComputedStyle(el).maxHeight);
      if (Number.isFinite(heightLimit)) setAvailableHeight(Math.max(1, heightLimit - 2));
    }
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    window.addEventListener('resize', measure);
    return () => { observer.disconnect(); window.removeEventListener('resize', measure); };
  }, []);

  useEffect(() => {
    if (!availableWidth || !nodes.length) return;
    let active = true;
    arrangeLesson(nodes.map(n => n.id), edges, width, height, vertical, availableWidth)
      .then(layout => { if (active) setArranged({ key: layoutKey, layout }); })
      .catch(() => { if (active) setArranged({ key: layoutKey }); });
    return () => { active = false; };
    // layoutKey captures the full layout inputs for graphs that have edges.
  }, [layoutKey, Boolean(availableWidth)]);

  useLayoutEffect(() => {
    if (lastPage.current === pageKey) return;
    lastPage.current = pageKey;
    region.current?.scrollTo({ left: 0, top: 0 });
    if (requestFocus.current) heading.current?.focus({ preventScroll: true });
    requestFocus.current = false;
  }, [pageKey]);

  const ready = arranged?.key === layoutKey;
  const layout = ready ? arranged.layout : undefined;
  const fit = layout ? Math.min(1, availableWidth / layout.width, availableHeight > 0 ? availableHeight / layout.height : 1) : 1;
  // Small dependency diagrams fit all their inputs and outputs on first open.
  // Long tapes retain readable node sizes and can be panned or explicitly fitted.
  const fitSmall = nodes.length <= 6 && edges.some(edge => edges.some(other =>
    other !== edge && (other.source === edge.source || other.target === edge.target)));
  const scale = requestedZoom?.key === pageKey ? requestedZoom.scale : fitSmall ? fit : Math.max(0.82, fit);
  const activeId = hover?.key === pageKey ? hover.id : undefined;
  const zoom = (value: number) => setRequestedZoom({ key: pageKey, scale: value });
  const selectedEdges = edges.some(edge => edge.kind === 'residual');
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null);
  function open(id: string) {
    requestFocus.current = true;
    onOpen(id);
  }

  return <section className={styles.graph} aria-labelledby={headingId}>
    {crumbs.length > 1 && <GraphBreadcrumbs items={crumbs} />}
    <div className={styles.head}>
      <div className={styles.heading}>
        <span className={styles.graphIcon}><Network size={20} aria-hidden="true" /></span>
        <div><h2 tabIndex={-1} ref={heading} id={headingId}>{title}</h2>
          {description && <p>{description}</p>}</div>
      </div>
      {layout && <div className={styles.zoom} role="group" aria-label="流程图缩放">
        <button aria-label="缩小流程图" title="缩小" disabled={scale <= 0.4} onClick={() => zoom(Math.max(0.4, scale - 0.15))}><Minus size={14} /></button>
        <span>{Math.round(scale * 100)}%</span>
        <button aria-label="放大流程图" title="放大" disabled={scale >= 1.6} onClick={() => zoom(Math.min(1.6, scale + 0.15))}><Plus size={14} /></button>
        <button aria-label="显示完整流程图" title="显示完整流程图" onClick={() => { zoom(fit); region.current?.scrollTo({ left: 0, top: 0 }); }}><Expand size={14} /></button>
      </div>}
    </div>
    <div className={styles.window} ref={region} role="region" aria-label={title + '画布'} tabIndex={0}
      onPointerDown={event => {
        if (event.pointerType !== 'mouse' || event.button !== 0 || (event.target as Element).closest('button')) return;
        const el = event.currentTarget;
        drag.current = { x: event.clientX, y: event.clientY, left: el.scrollLeft, top: el.scrollTop };
        el.setPointerCapture(event.pointerId);
      }}
      onPointerMove={event => {
        if (drag.current) {
          event.currentTarget.scrollLeft = drag.current.left + drag.current.x - event.clientX;
          event.currentTarget.scrollTop = drag.current.top + drag.current.y - event.clientY;
        }
      }}
      onLostPointerCapture={() => { drag.current = null; }}>
      {layout ? <div className={styles.mat} style={{ minWidth: layout.width * scale, minHeight: layout.height * scale }}>
        <div className={styles.scaledBox} style={{ width: layout.width * scale, height: layout.height * scale }}>
          <div className={styles.scene} style={{ width: layout.width, height: layout.height, transform: `scale(${scale})` }}>
            <svg className={styles.links} width={layout.width} height={layout.height} aria-hidden="true">
              <defs>
                <marker id={arrow} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8Z" fill="var(--wire)" /></marker>
                <marker id={arrow + '-skip'} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L8 4L0 8Z" fill="var(--skip-wire)" /></marker>
              </defs>
              {edges.map((edge, i) => <path key={i} d={layout.paths[i]} className={edge.kind === 'residual' ? styles.residual : styles.edge}
                data-lit={activeId ? (edge.source === activeId || edge.target === activeId) : undefined}
                markerEnd={`url(#${arrow}${edge.kind === 'residual' ? '-skip' : ''})`} />)}
            </svg>
            {nodes.map((node, i) => {
              const point = layout.positions.get(node.id);
              if (!point) return null;
              const Icon = node.icon ?? (node.expandable === false ? Braces : Layers3);
              const targets = edges.filter(edge => edge.source === node.id).map(edge => nodes.find(n => n.id === edge.target)?.label);
              return <button type="button" key={node.id} className={styles.node} data-tone={node.tone ?? 'mint'}
                data-selected={node.id === selectedId || undefined}
                onMouseEnter={() => setHover({ key: pageKey, id: node.id })} onMouseLeave={() => setHover(null)}
                onFocus={() => setHover({ key: pageKey, id: node.id })} onBlur={() => setHover(null)}
                style={{ left: point.x, top: point.y, width, height } as CSSProperties}
                aria-label={node.label} aria-describedby={headingId + '-node-' + i}
                title={[node.label, node.detail].filter(Boolean).join(' · ')} onClick={() => open(node.id)}>
                <span className={styles.illustration}><OperationGlyph icon={Icon} />
                  <span className={styles.openMark}>{node.preview && node.preview.nodes.length > 1 && node.preview.nodes.length <= 12
                    ? <NodeThumbnail graph={node.preview} />
                    : node.expandable === false ? <CornerDownRight size={15} /> : <GitFork size={15} />}</span>
                </span>
                <span className={styles.caption}><strong>{node.label}</strong>{node.detail && <small>{node.detail}</small>}</span>
                <span className={styles.sr} id={headingId + '-node-' + i}>{node.detail}。
                  {node.expandable === false ? '查看详情。' : '展开子图。'}{targets.length > 0 && '连至' + targets.join('、')}</span>
              </button>;
            })}
          </div>
        </div>
      </div> : ready && nodes.length ? <div className={styles.recovery}>
        <p role="status">图形排布暂时不可用，可以按名称打开节点。</p>
        {nodes.map(node => <button key={node.id} onClick={() => open(node.id)}>{node.label}</button>)}
      </div> : <p className={styles.loading} role="status">{nodes.length ? '正在排列节点…' : '当前记录没有这一层的节点。'}</p>}
    </div>
    <div className={styles.foot}>
      <span><MousePointer2 size={13} />点击节点{nodes.some(n => n.expandable !== false) ? '展开' : '查看详情'}</span>
      {selectedEdges && <span><i />残差旁路</span>}
    </div>
  </section>;
}
