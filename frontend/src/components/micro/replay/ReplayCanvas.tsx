import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { Line } from '@react-three/drei';
import { RotateCcw, ScanLine } from 'lucide-react';
import { exactScalar, formatScalar } from '../../common/ScalarFormat';
import { CameraGestures, useDragSurface, type DragMode } from '../../common/CameraGestures';
import { LabelProjector, SceneLabelOverlay, type SceneLabel } from '../../macro/SceneLabels';
import { axisLabel } from '../vectorSlice';
import { replayPlaneCoord } from './replayData';
import type { ReplayFrame, ReplayPlane } from './replayTypes';
import { barUnit, cellCenter, horizontalSpread, initialCameraPosition, inputPlot, mainPlot, signedHeight, type PlotLayout, type WorldPoint } from './replayGeometry';
import { makeMaskTexture, ReplayBars, Wires } from './ReplayBars';
import { availableWebGL, ReplayBoundary, ReplayOrbit } from './ReplayOrbit';
import { GroundLabels, TickProjector, type GroundTick } from './ReplayTicks';
import styles from './ReplayCanvas.module.css';

interface PlottedPlane {
  plane: ReplayPlane;
  plot: PlotLayout;
  row: number;
  col: number;
  domain: number;
  highlights: number[];
}
interface Props {
  traceId: string;
  frame: ReplayFrame | null;
  onPick: (plane: ReplayPlane, coord: number[]) => void;
  onFallback: () => void;
  onAvailableChange?: (available: boolean) => void;
}
const roleNames = {input: '输入', parameter: '权重', output: '输出'};
const planeName = (p: ReplayPlane) => p.title.startsWith(roleNames[p.role]+' · ') ? p.title : roleNames[p.role]+' · '+p.title;
const categorical = (p: ReplayPlane) => p.slot === 'ids' || p.slot === 'indices';

function cellIndex(plane: ReplayPlane, coord: number[]) {
  if (coord.length !== plane.ref.shape.length || coord.slice(0,-2).some((v, i) => v !== plane.coord[i])) return -1;
  const row = plane.rows.indexOf(coord.at(-2) ?? 0), col = plane.cols.indexOf(coord.at(-1) ?? 0);
  return row < 0 || col < 0 ? -1 : row * plane.cols.length + col;
}

function plotPlanes(frame: ReplayFrame | null, horizontalSpace: number): PlottedPlane[] {
  if (!frame) return [];
  const main = frame.planes.find(p => p.role === 'output');
  const others = frame.planes.filter(p => p !== main);
  return frame.planes.map(plane => {
    const base = plane === main ? mainPlot : inputPlot(others.indexOf(plane), others.length);
    const plot = { ...base, x: base.x * horizontalSpace,
      width: (plane.cols.length === 1 ? Math.min(base.width,.64) : base.width) * horizontalSpace,
      depth: plane.rows.length === 1 ? Math.min(base.depth,.7) : base.depth };
    const row = plane.rows.indexOf(plane.coord.at(-2) ?? 0), col = plane.cols.indexOf(plane.coord.at(-1) ?? 0);
    const recorded = plane.scale ?? (plane.ref.role === 'probs' ? 1 : plane.ref.stats?.abs_max);
    let domain = recorded ?? 0;
    if (recorded == null) for (const v of plane.values) if (Number.isFinite(v)) domain = Math.max(domain, Math.abs(v));
    const highlights = (plane.highlights ?? []).map(coord => cellIndex(plane, coord)).filter(i => i >= 0);
    return {plane, plot, row, col, domain, highlights};
  });
}

function ticks(count: number, selected: number) {
  if (count <= 8) return Array.from({length: count}, (_, i) => i);
  return [...new Set([0, selected >= 0 ? selected : Math.floor(count/2), count-1])].sort((a,b) => a-b);
}

function projectedLabels(items: PlottedPlane[]): SceneLabel[] {
  const labels: SceneLabel[] = items.map(({plane,plot}) => ({
    id: plane.key, active: plane.role === 'output',
    text: planeName(plane),
    position: [plot.x, .03, plot.z - plot.depth/2 -.13], lift: plane.role === 'output' ? 24 : 15,
  }));
  const main = items.find(item => item.plane.role === 'output');
  if (!main) return labels;
  const {plane, plot, row, col, domain} = main;
  if (plane.slot === 'indices' && row >= 0) {
    for (const c of ticks(plane.cols.length,col)) {
      const point = cellCenter(plot,row,c,plane.rows.length,plane.cols.length);
      const value = plane.values[row*plane.cols.length+c];
      labels.push({id:'expert-'+c, text:'专家 '+value, position:[point[0],.18,point[2]], active:c===col});
    }
  }
  const x = plot.x + plot.width/2 + .22, z = plot.z - plot.depth/2;
  if (!categorical(plane)) labels.push({id:'zero-height',text:'零平面',position:[x,0,z]});
  if (!categorical(plane) && domain > 0) {
    const label = Number(domain.toPrecision(3)).toString();
    labels.push({id:'positive-height',text:label,position:[x,barUnit,z]});
    if (plane.ref.role !== 'probs') labels.push({id:'negative-height',text:'−'+label,position:[x,-barUnit,z]});
  }
  return labels;
}

function groundTicks(item?: PlottedPlane): GroundTick[] {
  if (!item) return [];
  const {plot,plane,row,col} = item, nr = plane.rows.length, nc = plane.cols.length;
  const result: GroundTick[] = [];
  if (plane.ref.shape.length > 1) plane.rows.forEach((_,r) => {
    const [,,z] = cellCenter(plot,r,0,nr,nc);
    result.push({id:'row-'+r, text:plane.rowLabels[r], axis:'row', active:r===row, end:r===0||r===nr-1,
      position:[plot.x-plot.width/2-.14,0,z]});
  });
  plane.cols.forEach((_,c) => {
    const [x] = cellCenter(plot,0,c,nr,nc);
    result.push({id:'col-'+c, text:plane.colLabels[c], axis:'column', active:c===col, end:c===0||c===nc-1,
      position:[x,0,plot.z+plot.depth/2+.2]});
  });
  return result;
}

function cap(item: PlottedPlane): WorldPoint | null {
  if (item.row < 0 || item.col < 0) return null;
  const {plot, plane, row, col, domain} = item;
  const [x,,z] = cellCenter(plot,row,col,plane.rows.length,plane.cols.length);
  return [x, (categorical(plane) ? 0 : signedHeight(plane.values[row * plane.cols.length + col],domain)) + .025, z];
}

/** A camera-independent inset preserves the angle even when the bar chart is rotated. */
function RotationDial({rotation}: {rotation: NonNullable<ReplayFrame['plan']['rotation']>}) {
  const {x,y,outX,outY,angle} = rotation;
  const norm = Math.max(Math.hypot(x,y),Math.hypot(outX,outY));
  const factor = norm > 0 ? 30 / norm : 0;
  const origin = 40, start = Math.atan2(y,x), turn = angle % (2*Math.PI);
  const arc = Array.from({length:33},(_,i) => {
    const a = start + turn * i / 32;
    return `${i ? 'L' : 'M'} ${origin + 18*Math.cos(a)} ${origin - 18*Math.sin(a)}`;
  }).join(' ');
  return <div className={styles.dial}><strong>成对维度的旋转</strong>
    <svg viewBox="0 0 80 80" role="img" aria-label={`原向量分量 ${x}、${y}；旋转后 ${outX}、${outY}，转角 ${angle} 弧度`}>
      <circle cx={origin} cy={origin} r="31" fill="none" stroke="#c0b9d7"/>
      <path d="M5 40 H75 M40 5 V75" fill="none" stroke="#d3cede"/>
      <path d={arc} fill="none" stroke="#ba6b2d" strokeWidth="1.5"/>
      {[{a:x,b:y,color:'#493991'},{a:outX,b:outY,color:'#c17432'}].map(({a,b,color},i) =>
        <g key={i}><line x1={origin} y1={origin} x2={origin+a*factor} y2={origin-b*factor} stroke={color}
          strokeWidth={i===0?3.5:2}/><circle cx={origin+a*factor} cy={origin-b*factor} r={i===0?3.5:2.5} fill={color}/></g>)}
    </svg></div>;
}

function Plots({frame, items, onPick, onHover}: {
  frame: ReplayFrame | null; items: PlottedPlane[]; onPick: Props['onPick'];
  onHover: (plane: ReplayPlane, index: number | null) => void;
}) {
  const mask = useMemo(makeMaskTexture, []);
  useEffect(() => () => mask.dispose(), [mask]);
  const attachments: WorldPoint[] = [];
  const expertLinks: {points: WorldPoint[]; weight: number; key: string}[] = [];
  for (const [a,b] of frame?.plan.connections ?? []) {
    const left = items.find(i => i.plane.key === a), right = items.find(i => i.plane.key === b);
    const start = left && cap(left), end = right && cap(right);
    if (!start || !end || !left) continue;
    const expert = /^expert_(\d+)$/.exec(left.plane.slot);
    const route = frame?.provenance?.kind === 'moe_route' ? frame.provenance : undefined;
    const weight = route && expert ? route.selected_weights[route.selected_experts.indexOf(Number(expert[1]))] : undefined;
    if (typeof weight === 'number' && Number.isFinite(weight)) expertLinks.push({points:[start,end],weight,key:a});
    else attachments.push(start,end);
  }
  const primary = items.find(item => item.plane.role === 'output');
  const scaleTicks: WorldPoint[] = [];
  if (primary && !categorical(primary.plane)) {
    const p = primary.plot, x = p.x + p.width/2 + .22, z = p.z - p.depth/2;
    const levels = primary.plane.ref.role === 'probs' ? [0,barUnit] : [-barUnit,0,barUnit];
    scaleTicks.push([x,levels[0],z],[x,barUnit,z]);
    for (const y of levels) scaleTicks.push([x-.07,y,z],[x+.07,y,z]);
  }
  return <>
    <hemisphereLight args={['#f2f7ff','#bdc5db',1.65]}/>
    <directionalLight position={[-3,7,6]} intensity={2.1}/>
    <directionalLight position={[3,4,-4]} intensity={1.2} color="#bfdfff"/>
    <Wires points={scaleTicks} color="#918aa6"/>
    {items.map(({plane,plot,row,col,domain,highlights}) => <ReplayBars key={plane.key}
      values={plane.values} rows={plane.rows.length} cols={plane.cols.length} plot={plot} domain={domain}
      selectedRow={row} selectedCol={col} mark={plane.mark} highlights={highlights}
      probability={plane.ref.role === 'probs'} categorical={categorical(plane)} mask={mask}
      onPick={index => onPick(plane, replayPlaneCoord(plane,index))}
      onHover={index => onHover(plane,index)} />)}
    <Wires points={attachments} color="#b07c27" opacity={.83}/>
    {expertLinks.map(link => <Line key={link.key} points={link.points} color="#ab6d25" lineWidth={1 + 3*link.weight}/>)}
  </>;
}

const replayCamera = {position: initialCameraPosition, near: .05, far: 100};

export function ReplayCanvas({traceId, frame, onPick, onFallback, onAvailableChange}: Props) {
  const [supported, setSupported] = useState(availableWebGL);
  const [dragMode,setDragMode] = useState<DragMode>('orbit');
  const gestures = useDragSurface();
  useEffect(() => { onAvailableChange?.(supported); }, [supported, onAvailableChange]);
  const [attempt,setAttempt] = useState(0), [reset,setReset] = useState(0);
  const [hover, setHover] = useState<{plane: ReplayPlane; index: number} | null>(null);
  const stage = useRef<HTMLDivElement>(null);
  const [viewport,setViewport] = useState({width:800, height:360});
  const overlay = useRef<HTMLDivElement>(null);
  const axisOverlay = useRef<SVGSVGElement>(null);
  useLayoutEffect(() => {
    const el=stage.current;
    if (!el) return;
    const resize=()=>{ if (el.clientWidth && el.clientHeight) setViewport({width:el.clientWidth,height:el.clientHeight}); };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(el); return () => observer.disconnect();
  }, []);
  // Use the available horizontal space for the two tensor groups, while keeping
  // the vertical value axis constant and the positions stable between tape steps.
  const horizontalSpace = horizontalSpread(viewport.width,viewport.height);
  const items = useMemo(() => plotPlanes(frame,horizontalSpace), [frame,horizontalSpace]);
  const labels = useMemo(() => projectedLabels(items), [items]);
  const lost = useCallback(() => setSupported(false), []);
  const hoverCell = useCallback((plane: ReplayPlane,index: number | null) =>
    setHover(previous => index === null ? null : previous?.plane === plane && previous.index === index ? previous : {plane,index}), []);
  const count = items.reduce((n,item) => n + item.plane.values.length,0);
  const currentHover = hover && items.some(i => i.plane === hover.plane) ? hover : null;
  const output = items.find(i => i.plane.role === 'output');
  const ground = useMemo(() => groundTicks(output), [output]);
  const fallback = <div className={styles.fallback} role="status">
    <strong>三维画布暂不可用</strong>
    <span>浏览器需要 WebGL 2 和硬件加速，二维视图可以继续看同一步。</span>
    <div><button type="button" onClick={() => {setSupported(availableWebGL());setAttempt(n=>n+1);}}>重试三维画布</button>
      <button type="button" onClick={onFallback}>返回二维读数</button></div>
  </div>;
  return <section className={styles.panel} aria-label="逐运算三维画布">
    <div className={styles.tools}>
      <CameraGestures mode={dragMode} onMode={setDragMode} disabled={!supported}/>
      <span><ScanLine size={15} aria-hidden="true"/>右键平移 · 滚轮缩放 · 点格看原值</span>
      <button type="button" disabled={!supported} onClick={() => setReset(n=>n+1)}><RotateCcw size={13}/>复位视角</button>
    </div>
    <div ref={stage} className={styles.stage} data-drag-mode={dragMode} {...gestures}
      data-visible-instances={supported ? count : 0} onPointerLeave={() => setHover(null)}>
      {supported ? <ReplayBoundary key={attempt} fallback={fallback} onFailure={lost}>
        <Canvas orthographic camera={replayCamera} frameloop="demand" dpr={[1.35,1.8]} fallback={fallback}>
          <ReplayOrbit traceId={traceId} reset={reset} onLost={lost} dragMode={dragMode}/>
          <Plots frame={frame} items={items} onPick={onPick} onHover={hoverCell}/>
          <LabelProjector labels={labels} overlay={overlay}/>
          {output && <TickProjector ticks={ground} overlay={axisOverlay} center={[output.plot.x,0,output.plot.z]}/>}
        </Canvas>
        <SceneLabelOverlay labels={labels} overlay={overlay}/>
        <GroundLabels ticks={ground} overlay={axisOverlay}/>
        {frame?.plan.rotation && <RotationDial rotation={frame.plan.rotation}/>}
      </ReplayBoundary> : fallback}
    </div>
    <div className={styles.legend}>
      <span><i className={styles.positive}/>正值向上</span><span><i className={styles.negative}/>负值向下</span>
      {items.some(i=>i.plane.values.includes(-Infinity)) && <span><i className={styles.mask}/>斜纹 −∞</span>}
      {items.some(i=>i.plane.values.includes(Infinity)) && <span><i className={styles.infinity}/>洋红 +∞</span>}
      {items.some(i=>i.plane.values.includes(NaN)) && <span><i className={styles.nan}/>黄色 NaN</span>}
      {items.some(i=>i.highlights.length) && <span><i className={styles.maximum}/>金框标记</span>}
      {items.some(i=>categorical(i.plane)) && <span><i className={styles.category}/>编号平铺显示</span>}
      {frame?.provenance?.kind === 'moe_route' && items.some(i => /^expert_\d+$/.test(i.plane.slot)) &&
        <span>专家连线越粗，入选权重越大</span>}
      {frame?.plan.rotation && <span>旋转前为靛蓝，旋转后为橙色 · 转角 {formatScalar(frame.plan.rotation.angle,4)} 弧度</span>}
      <small>{supported ? count : 0} 个可见数据格</small>
    </div>
    {output && <p className={styles.axis}>
      横轴 · {axisLabel(output.plane.ref.axis_names.at(-1) ?? '分量')}
      {output.plane.ref.shape.length > 1 && <>　行轴 · {axisLabel(output.plane.ref.axis_names.at(-2)!)}</>}
      {categorical(output.plane) ? '　每格记录一个入选编号' : output.plane.ref.role === 'probs' ? '　柱高 · 概率 0–1' :
        output.domain > 0 ? <>　输出满刻度 ±{Number(output.domain.toPrecision(4))}</> : '　有限输出位于零平面'}
    </p>}
    {currentHover && <output className={styles.hover}>{planeName(currentHover.plane)}
      {' '}[{replayPlaneCoord(currentHover.plane,currentHover.index).join(', ')}] = {exactScalar(currentHover.plane.values[currentHover.index])}</output>}
  </section>;
}
