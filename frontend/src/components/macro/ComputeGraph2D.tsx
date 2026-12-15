/// <reference types="vite/client" />
import { memo, useEffect, useMemo, useRef, useState, type CSSProperties, type FormEvent } from 'react';
import {
  Background, BaseEdge, Controls, Handle, MarkerType, MiniMap, Position, ReactFlow,
  type Edge, type EdgeProps, type Node, type NodeProps, type ReactFlowInstance, type XYPosition,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import ELK, { type ElkNode } from 'elkjs/lib/elk.bundled.js';
import { Search } from 'lucide-react';
import type { TraceSummary } from '../../types/api';
import { formatScalar } from '../common/ScalarFormat';
import { buildComputeGraph, type ComputeNode, type GraphLevel, type LayerScope } from './graphBuilder';
import styles from './ComputeGraph.module.css';

const width = 206;
const height = 130;
const elk = new ELK();
const levels: [GraphLevel, string][] = [['macro', '宏观'], ['block', '子模块'], ['atomic', '原子算子']];
const categoryColors: Record<string, string> = {
  lookup: '#5d47ad', transformer: '#4265ae', rmsnorm: '#6954a8', attention: '#386f99',
  residual: '#956011', ffn: '#b44e61', moe_route: '#92539c', matmul: '#4265ae',
  sampling: '#946315', softmax: '#7150ad', elementwise: '#a75243', rope: '#5f5c9e', reshape: '#62677a',
};
const nodeColor = (node: ComputeNode) => categoryColors[node.category] ?? '#62677a';
type Graph = ReturnType<typeof buildComputeGraph>;
type GraphLayout = {
  graph: Graph;
  positions: Map<string, XYPosition>;
  paths: Map<string, string>;
  ports?: Map<string, {incoming?: Position; outgoing?: Position}>;
};

// Only fold a linear overview. Layers with branches and residual connections
// still use the routed ELK graph below.
function overviewColumns(count: number, viewport: HTMLElement) {
  let best = count;
  let bestScale = 0;
  for (let cols = count; cols >= 1; cols--) {
    const rows = Math.ceil(count / cols);
    const xFit = viewport.clientWidth / (cols * width + (cols - 1) * 48);
    const yFit = viewport.clientHeight / (rows * height + (rows - 1) * 42);
    const scale = Math.min(xFit, yFit, 1.3);
    if (scale > bestScale) {
      bestScale = scale;
      best = cols;
    }
  }
  return best;
}

function foldedOverview(graph: Graph, columns: number): GraphLayout {
  const positions = new Map<string, XYPosition>();
  const paths = new Map<string, string>();
  const ports: NonNullable<GraphLayout['ports']> = new Map();
  for (const [index, node] of graph.nodes.entries()) {
    const row = Math.floor(index / columns);
    const column = row % 2 === 0 ? index % columns : columns - 1 - index % columns;
    positions.set(node.id, {x: column * (width + 48), y: row * (height + 42)});
    ports.set(node.id, {});
  }
  for (const edge of graph.edges) {
    const start = positions.get(edge.source)!;
    const end = positions.get(edge.target)!;
    const down = start.y !== end.y;
    const right = start.x < end.x;
    ports.get(edge.source)!.outgoing = down ? Position.Bottom : right ? Position.Right : Position.Left;
    ports.get(edge.target)!.incoming = down ? Position.Top : right ? Position.Left : Position.Right;
    const path = down ? `M${start.x + width/2} ${start.y + height} V${end.y}`
      : `M${right ? start.x+width : start.x} ${start.y + height/2} H${right ? end.x : end.x+width}`;
    paths.set(edge.id, path);
  }
  return {graph, positions, paths, ports};
}

async function arrange(graph: Graph): Promise<GraphLayout> {
  const specification: ElkNode = {
    id: 'computation', layoutOptions: {
      'elk.algorithm': 'layered', 'elk.direction': 'RIGHT', 'elk.edgeRouting': 'ORTHOGONAL',
      'elk.layered.spacing.nodeNodeBetweenLayers': '55', 'elk.spacing.nodeNode': '30',
    },
    children: graph.nodes.map(({ id }) => ({
      id, width, height, layoutOptions: { 'elk.portConstraints': 'FIXED_POS' },
      ports: [
        { id: id + '/in', x: 0, y: height / 2, width: 0, height: 0, layoutOptions: { 'elk.port.side': 'WEST' } },
        { id: id + '/out', x: width, y: height / 2, width: 0, height: 0, layoutOptions: { 'elk.port.side': 'EAST' } },
      ],
    })),
    edges: graph.edges.map(edge => ({ id: edge.id, sources: [edge.source + '/out'], targets: [edge.target + '/in'] })),
  };
  const layout = await elk.layout(specification);
  const positions = new Map((layout.children ?? []).map(node => [node.id, { x: node.x!, y: node.y! }]));
  const paths = new Map<string, string>();
  for (const edge of layout.edges ?? []) {
    const path = edge.sections?.map(section => {
      const points = [section.startPoint, ...section.bendPoints ?? [], section.endPoint];
      return points.map(({ x, y }, i) => `${i === 0 ? 'M' : 'L'}${x} ${y}`).join(' ');
    }).join(' ');
    if (path) paths.set(edge.id, path);
  }
  return { graph, positions, paths };
}

type Card = Node<{ item: ComputeNode; energyRatio: number | null; incoming?:Position; outgoing?:Position }, 'operation'>;
type Wire = Edge<{ path: string }, 'dependency'>;

const OpCard = memo(function OpCard({ data: { item, energyRatio, incoming, outgoing }, selected }: NodeProps<Card>) {
  const [title, subtitle] = item.title.split(/\s*[（(]/, 2);
  const norm = item.output?.stats?.l2_norm ?? null;
  const energyLabel = energyRatio === null ? '缺少有限值能量统计' :
    `输出能量（L2 范数的平方）占当前图最大输出能量的 ${(energyRatio * 100).toPrecision(4)}%`;
  return <>
    {incoming && <Handle type="target" position={incoming} isConnectable={false} className={styles.port} />}
    <button type="button" className={styles.card} aria-pressed={selected} aria-label={item.title}
      style={{ '--node-color': nodeColor(item) } as CSSProperties}>
      <span className={styles.index}><span>{item.layer === null ? '模型' : `第 ${item.layer + 1} 层`}</span>
        <span title={item.op.op_id}>{item.ops.length === 1 ? `第 ${item.op.op_index+1} 步` : `${item.ops.length} 个算子`}</span></span>
      <strong>{title}</strong><span className={styles.subtitle}>{subtitle?.replace(/[)）]$/, '') ?? item.op.op_type}</span>
      <span className={styles.shape} title={item.output?.name}>输出 [{item.output?.shape.join(', ') ?? '—'}]</span>
      <span className={styles.metrics}><span title={`输出 L2 范数 ${norm ?? '—'}`}>L2 {formatScalar(norm, 3)}</span>
        <span title={`算子累计耗时 ${item.durationMs} ms`}>{formatScalar(item.durationMs, 3)} ms</span></span>
      <span className={styles.energy} title={energyLabel} aria-label={energyLabel}>
        <span style={{ width: `${100 * (energyRatio ?? 0)}%` }} /></span>
    </button>
    {outgoing && <Handle type="source" position={outgoing} isConnectable={false} className={styles.port} />}
  </>;
});

function Dependency({ id, data, style, markerEnd }: EdgeProps<Wire>) {
  return <BaseEdge id={id} path={data!.path} style={style} markerEnd={markerEnd} />;
}
const nodeTypes = { operation: OpCard };
const edgeTypes = { dependency: Dependency };
const labels = {
  'controls.ariaLabel': '计算图缩放控制', 'controls.zoomIn.ariaLabel': '放大', 'controls.zoomOut.ariaLabel': '缩小',
  'controls.fitView.ariaLabel': '显示全图', 'minimap.ariaLabel': '计算图导航缩略图', 'handle.ariaLabel': '张量连接点',
};

interface GraphProps {
  trace: TraceSummary;
  selectedOpId: string | null;
  onSelect: (id: string) => void;
  onNodeChange?: (node: ComputeNode | null) => void;
}

export function ComputeGraph2D({ trace, selectedOpId, onSelect, onNodeChange }: GraphProps) {
  const [level, setLevel] = useState<GraphLevel>('macro');
  const layers = useMemo(() => [...new Set(trace.ops.flatMap(op => op.layer_idx === null ? [] : [op.layer_idx]))].sort((a, b) => a - b), [trace]);
  const [scope, setScope] = useState<LayerScope>(() => layers[0] ?? 'all');
  const activeScope = scope === 'all' || layers.includes(scope) ? scope : layers[0] ?? 'all';
  const graph = useMemo(() => buildComputeGraph(trace, level, activeScope), [trace, level, activeScope]);
  const selected = useMemo(() => graph.nodes.find(node => node.ops.some(op => op.op_id === selectedOpId)) ?? null, [graph, selectedOpId]);
  useEffect(() => onNodeChange?.(selected), [onNodeChange, selected]);

  const [layout, setLayout] = useState<GraphLayout | null>(null);
  const [failedGraph, setFailedGraph] = useState<Graph | null>(null);
  const flow = useRef<ReactFlowInstance<Card, Wire> | null>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [columns, setColumns] = useState(0);
  const linear = level === 'macro' && graph.edges.length === graph.nodes.length-1 &&
    graph.edges.every((edge,i)=>edge.source===graph.nodes[i].id && edge.target===graph.nodes[i+1].id);
  useEffect(() => {
    const host = stage.current;
    if (!linear || !host) return;
    let frame = 0;
    const measure = () => {
      if (!host.clientWidth || !host.clientHeight) return;
      setColumns(overviewColumns(graph.nodes.length,host));
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        void flow.current?.fitView({padding:.12,maxZoom:1.12});
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(host);
    return () => { observer.disconnect(); cancelAnimationFrame(frame); };
  }, [linear,graph]);
  useEffect(() => {
    if (linear) return;
    let current = true;
    Promise.resolve().then(async () => {
      if (!current) return;
      try {
        const next = await arrange(graph);
        if (current) setLayout(next);
      } catch {
        if (current) setFailedGraph(graph);
      }
    });
    return () => { current = false; };
  }, [graph,linear]);

  const positioned = useMemo(() => {
    if (linear) return columns ? foldedOverview(graph,columns) : null;
    return layout?.graph === graph ? layout : null;
  },[linear,columns,graph,layout]);
  const nodes = useMemo<Card[]>(() => {
    if (!positioned) return [];
    const maxNorm = graph.nodes.reduce((max, node) => Math.max(max, node.output?.stats?.l2_norm ?? 0), 0);
    return graph.nodes.map(item => {
      const norm = item.output?.stats?.l2_norm;
      const energyRatio = norm == null ? null : maxNorm === 0 ? 0 : (norm / maxNorm) ** 2;
      return { id: item.id, type: 'operation', position: positioned.positions.get(item.id)!, width, height,
        data: { item, energyRatio, ...(positioned.ports?.get(item.id) ?? {incoming:Position.Left, outgoing:Position.Right}) },
        selected: item === selected };
    });
  }, [graph, positioned, selected]);
  const edges = useMemo<Wire[]>(() => positioned ? graph.edges.map(edge => {
    const outgoing = edge.source === selected?.id, incoming = edge.target === selected?.id;
    const color = incoming ? '#1566d2' : outgoing ? '#7444d3' : edge.residual ? '#9a651a' : '#879bb6';
    return { ...edge, type: 'dependency', data: { path: positioned.paths.get(edge.id) ?? '' },
      zIndex: incoming || outgoing ? 1 : 0, markerEnd: { type: MarkerType.ArrowClosed, color },
      style: { stroke: color, strokeWidth: incoming || outgoing ? 3 : 1.8, strokeDasharray: edge.residual ? '7 4' : undefined },
    };
  }) : [], [graph, positioned, selected]);

  const [query, setQuery] = useState('');
  const [searchStatus, setSearchStatus] = useState('');
  const previousMatch = useRef(-1);
  useEffect(() => { previousMatch.current = -1; setSearchStatus(''); }, [query, graph]);

  function chooseScope(next: LayerScope) {
    setScope(next);
    if (next === 'all' || selected?.layer === next) return;
    const from = trace.ops.find(op=>op.op_id===selectedOpId);
    const layer = trace.ops.filter(op=>op.layer_idx===next);
    const matching = from && layer.find(op=>op.block===from.block && op.op_type===from.op_type &&
      op.attributes.expert_idx===from.attributes.expert_idx);
    const destination = matching ?? layer[0];
    if (destination) onSelect(destination.op_id);
  }

  function focusNode(node: ComputeNode) {
    const position = positioned?.positions.get(node.id);
    if (position) void flow.current?.setCenter(position.x + width / 2, position.y + height / 2, { zoom: 1.05, duration: 220 });
  }

  const lastSelected = useRef(selected?.id);
  useEffect(() => {
    const changed = lastSelected.current !== selected?.id;
    lastSelected.current = selected?.id;
    if (!changed || !positioned || !selected || !flow.current || !stage.current) return;
    const position = positioned.positions.get(selected.id)!;
    const viewport = flow.current.getViewport();
    const x = position.x * viewport.zoom + viewport.x, y = position.y * viewport.zoom + viewport.y;
    if (x + width * viewport.zoom < 0 || x > stage.current.clientWidth || y + height * viewport.zoom < 0 || y > stage.current.clientHeight) {
      focusNode(selected);
    }
  }, [selected, positioned]);

  function locate(event: FormEvent) {
    event.preventDefault();
    const term = query.trim().toLowerCase();
    if (!term) {
      if (selected) focusNode(selected);
      return;
    }
    const targets = level==='atomic' && activeScope!=='all'
      ? graph.nodes.filter(node=>node.layer===activeScope)
      : graph.nodes;
    const matches = targets.flatMap(node => {
      if (node.title.toLowerCase().includes(term)) return [{ node, op: node.op }];
      return node.ops.filter(op => [op.op_id, op.op_type, op.display_name, op.parent_group].some(text => text.toLowerCase().includes(term)))
        .map(op => ({ node, op }));
    });
    if (!matches.length) {
      setSearchStatus(level==='atomic' && activeScope!=='all'
        ? `第 ${activeScope+1} 层未找到匹配算子。可切换到「全部层」搜索整条记录。`
        : '未找到匹配算子');
      return;
    }
    const index = (previousMatch.current + 1) % matches.length;
    previousMatch.current = index;
    const hit = matches[index];
    onSelect(hit.op.op_id);
    focusNode(hit.node);
    setSearchStatus(`${index + 1} / ${matches.length} · ${hit.op.display_name}`);
  }

  function expand(node: ComputeNode) {
    if (node.id === node.op.op_id) return;
    if (node.layer !== null && level === 'macro') setLevel('block');
    else {
      setScope(node.layer ?? 'all');
      setLevel('atomic');
    }
  }

  // The overview fits every stage. In a long expanded diagram, keep the
  // selected operator and its neighbours readable; “显示全图” still fits all.
  const focusIndex = Math.max(0, graph.nodes.findIndex(node => node === selected));
  const initialNodes = level === 'macro' ? undefined : graph.nodes.slice(Math.max(0, focusIndex - 1), focusIndex + 3);
  return <section className={styles.panel} aria-label="分层计算图">
    <div className={styles.toolbar}>
      <div className={styles.heading}><h3>分层计算图</h3><span>{nodes.length || graph.nodes.length} 个节点 · {graph.edges.length} 条依赖</span></div>
      <div className={styles.switches} role="group" aria-label="计算图粒度">
        {levels.map(([id, label]) => <button type="button" key={id} aria-pressed={id === level}
          onClick={() => {
            if (id==='atomic' && level!=='atomic' && selected?.layer!=null) setScope(selected.layer);
            setLevel(id);
          }}>{label}</button>)}
      </div>
      {level === 'atomic' && <select aria-label="展开原子算子的层" value={activeScope}
        onChange={event => chooseScope(event.target.value === 'all' ? 'all' : Number(event.target.value))}>
        {layers.map(layer => <option key={layer} value={layer}>第 {layer + 1} 层</option>)}<option value="all">全部层</option>
      </select>}
      <form className={styles.search} onSubmit={locate}>
        <input type="search" value={query} aria-label="搜索算子名称或编号" placeholder="搜索名称或算子编号" onChange={event => setQuery(event.target.value)} />
        <button type="submit" disabled={!positioned || (!selected && !query.trim())} title={query.trim() ? '定位下一个匹配算子' : '定位选中节点'}><Search size={14} />定位</button>
      </form>
    </div>
    {searchStatus && <p role="status" className={styles.searchStatus}>{searchStatus}</p>}
    <div ref={stage} className={styles.stage}>
      {positioned && nodes.length > 0 ? <ReactFlow<Card, Wire> key={linear ? columns : level} nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
        onInit={instance => { flow.current = instance; }} onNodeClick={(_, node) => onSelect(node.data.item.op.op_id)}
        onNodeDoubleClick={(_, node) => expand(node.data.item)}
        nodesDraggable={false} nodesConnectable={false} nodesFocusable={false} edgesFocusable={false} elementsSelectable={false}
        zoomOnDoubleClick={false} deleteKeyCode={null} minZoom={0.02} maxZoom={2.6} fitView
        fitViewOptions={{ nodes: initialNodes, padding: 0.12, maxZoom: 1.12 }}
        ariaLabelConfig={labels} colorMode="light">
        <Background gap={18} size={1} color="#c3d4ef" />
        <Controls orientation="horizontal" showInteractive={false} fitViewOptions={{ padding: 0.12, maxZoom: 1.12 }} />
        <MiniMap<Card> pannable zoomable ariaLabel="计算图导航缩略图" style={{ width: 116, height: 70 }}
          nodeColor={node => nodeColor(node.data.item)} bgColor="#f6f9ff" maskColor="#cfdcf188" maskStrokeColor="#809bcf" />
      </ReactFlow> : <div role="status" className={styles.message}>{failedGraph === graph ? '计算图布局失败，请切换粒度重试。' :
        !graph.nodes.length ? '当前追踪没有算子记录。' : '正在排列计算依赖…'}</div>}
    </div>
    <div className={styles.legend}><span>上游输入</span><span>下游输出</span><span>残差旁路</span>
      <small>{level==='atomic' && activeScope!=='all' ? `正在搜索第 ${activeScope+1} 层，其他层折叠显示。` : '点节点看详情，双击展开内部步骤。'}条形长度表示输出平方和相对本图最大值的比例。</small>
    </div>
  </section>;
}

export default ComputeGraph2D;
