import { lazy, Suspense, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore, type ReactNode } from 'react';
import { Canvas, type ThreeEvent } from '@react-three/fiber';
import { Focus, Maximize, Minimize, Moon, PanelsTopLeft, Play, RotateCcw, Sigma, Sun } from 'lucide-react';
import { availableWebGL, ReplayBoundary } from '../micro/replay/ReplayOrbit';
import { LabelProjector, type SceneLabel } from './SceneLabels';
import { colorFor, headColors, StructureGlyph } from './StructureParts';
import { CassetteBase, CassetteInterior, ClosedLayer, Lid } from './OpticalCassette';
import { OpticalStudio } from './OpticalStudio';
import { StructureCamera } from './StructureCamera';
import { CameraGestures, useDragSurface, type DragMode } from '../common/CameraGestures';
import { KatexFormula } from '../common/KatexFormula';
import { componentFormula } from '../spatial/componentFormula';
import { buildStructureSpace, type Cassette, type StructureSpace } from './structureSpace';
import { layerWires, StructureWires } from './StructureWires';
import type { ModelStructure } from './structureTypes';
import type { Point3 } from './cityLayout';
import styles from './StructureCanvas.module.css';

import type { MathSource } from '../spatial/spatialTypes';

const SpatialLesson=lazy(()=>import('../spatial/SpatialLesson'));

interface Props {
  math?: MathSource;
  mathOpen?:boolean;
  onMath?:(open:boolean)=>void;
  structure: ModelStructure;
  expandedStageId: string | null;
  selectedId: string | null;
  onPick: (id: string) => void;
  navigation?: ReactNode;
}

function Casing({item, selectedId, pick, hover, traced, night, reducedMotion}: {
  item: Cassette; selectedId: string | null; pick: (id: string) => void; hover: (id: string | null) => void;
  traced: boolean; night: boolean; reducedMotion: boolean;
}) {
  const layer = item.stage.kind === 'layer';
  const links = useMemo(() => layerWires(item,traced),[item,traced]);
  const partSelected = item.parts.some(p => p.part.id === selectedId);
  const related = useMemo(() => {
    const ids = new Set([selectedId]);
    for (const edge of item.stage.edges) {
      if (edge.from === selectedId) ids.add(edge.to);
      if (edge.to === selectedId) ids.add(edge.from);
    }
    return ids;
  },[item.stage.edges,selectedId]);
  const activate = (event: ThreeEvent<MouseEvent>, id:string) => {
    if(event.delta>4) return;
    event.stopPropagation(); pick(id);
  };
  const point = (event: ThreeEvent<PointerEvent>, id:string) => {event.stopPropagation(); hover(id);};
  return <group position={[item.x,0,0]} name={'structure:'+item.stage.id} userData={{structureId:item.stage.id}}
    onClick={e=>activate(e,item.stage.id)} onPointerOver={e=>point(e,item.stage.id)} onPointerOut={()=>hover(null)}>
    <CassetteBase item={item} active={item.open || selectedId===item.stage.id} night={night}/>
    {layer || item.open ? <>
      {item.open ? <>
        <CassetteInterior item={item} night={night}/>
        <StructureWires wires={links} onPick={pick} selectedId={partSelected ? selectedId : null} dark={night} reducedMotion={reducedMotion}/>
        {item.parts.map(({part,at,size})=><group key={part.id} position={at}
          name={'structure:'+part.id} userData={{structureId:part.id}}
          onClick={e=>activate(e,part.id)} onPointerOver={e=>point(e,part.id)} onPointerOut={()=>hover(null)}>
          <StructureGlyph kind={part.kind} partId={part.id} active={part.id===selectedId} night={night}
            subdued={partSelected && !related.has(part.id)} inactive={traced && part.kind==='expert' && part.opIds.length===0}
            size={size} color={part.kind==='head' && part.kvHeadIndex!=null
              ? headColors[part.kvHeadIndex%headColors.length] : undefined}/>
        </group>)}
      </> : <ClosedLayer item={item} traced={traced}/>}
      <Lid item={item} night={night} reducedMotion={reducedMotion}/>
    </> : <group position={[0,.81,0]}>
      <StructureGlyph kind={item.stage.kind} active={item.stage.id===selectedId} night={night}
        size={item.stage.kind==='embedding' ? 1.50 : item.stage.kind==='vocabulary' ? 1.26 : 1.18}/>
    </group>}
  </group>;
}

const Machine = memo(function Machine({space, structure, selectedId, onPick, onHover, night, reducedMotion}: {
  space: StructureSpace; structure: ModelStructure; selectedId: string | null;
  onPick: (id:string)=>void; onHover: (id:string | null)=>void; night:boolean; reducedMotion:boolean;
}) {
  const wires = useMemo(()=>{
    const items = new Map(space.cases.map(c=>[c.stage.id,c]));
    return structure.edges.flatMap(edge=>{
      const left=items.get(edge.from),right=items.get(edge.to);
      if(!left || !right) return [];
      const endpoint=(c:Cassette, side: -1 | 1):Point3 => {
        const edgeX = c.open ? c.width/2-.52 : c.stage.kind==='layer' ? c.width/2-.2 : 0;
        return [c.x+side*edgeX,.68,0];
      };
      const direction = right.x >= left.x ? 1 : -1;
      return [{from:endpoint(left,direction),to:endpoint(right,direction === 1 ? -1 : 1),sourceId:edge.from,targetId:edge.to,kind:edge.kind}];
    });
  },[structure.edges,space]);
  return <>
    <OpticalStudio space={space} night={night}/>
    <StructureWires wires={wires} onPick={onPick} selectedId={selectedId} dark={night} reducedMotion={reducedMotion}/>
    {space.cases.map(item=><Casing key={item.stage.id} item={item} selectedId={selectedId} pick={onPick} hover={onHover}
      traced={structure.hasTrace !== false} night={night} reducedMotion={reducedMotion}/>)}
  </>;
});

const projectionSymbols: Record<string,string> = {query:'Q',key:'K',value:'V'};

function labelsFor(space: StructureSpace, selected: string | null, mobile: boolean): SceneLabel[] {
  const labels: SceneLabel[] = [];
  const layers = space.cases.filter(item=>item.stage.kind==='layer');
  const step = Math.max(1, Math.ceil(layers.length / (mobile ? 2 : 6)));
  for(const [i,item] of space.cases.entries()) {
    if(!space.focus && selected !== item.stage.id) {
      if (mobile && (item.stage.kind==='finalNorm' || item.stage.kind==='vocabulary')) continue;
      if (item.stage.kind==='layer' && item !== layers.at(-1) && (item.stage.layer ?? i) % step) continue;
    }
    if(space.focus && !item.open && Math.abs(item.x-space.focus.x) > 9) continue;
    if(space.focus && !item.open && mobile) continue;
    const y = item.open ? 1.05 : item.stage.kind==='layer' ? 1.25 : .99;
    labels.push({id:item.stage.id,text:item.stage.label,lift:space.focus ? 11 : mobile ? 21 : 30,position:[item.x,y,item.open ? -2.48 : -.41],
      active: item.open || item.stage.id===selected});
    if(!item.open) continue;
    const preferred = new Set(mobile ? ['head','mix','router'] : ['query','key','value','head','mix','gate','router','expert','combine']);
    const selectedPart=item.parts.find(p=>p.part.id===selected)?.part;
    const neighbors = new Set<string>();
    const downstream = new Set<string>();
    for (const edge of item.stage.edges) {
      if (edge.from === selected) { neighbors.add(edge.to); downstream.add(edge.to); }
      if (edge.to === selected) neighbors.add(edge.from);
    }
    const seen = new Set<string>();
    for(const {part,at} of item.parts) {
      const isSelected=part.id===selected;
      if (mobile && selectedPart && !isSelected && !(downstream.size===1 && downstream.has(part.id))) continue;
      if (selectedPart && !isSelected && !neighbors.has(part.id)) continue;
      if (item.stage.kind === 'layer' && !isSelected &&
        ((!selectedPart && !preferred.has(part.kind)) || seen.has(part.kind) || (selectedPart && part.kind===selectedPart.kind))) continue;
      seen.add(part.kind);
      const projection = projectionSymbols[part.kind];
      const text = item.stage.kind !== 'layer' || (mobile && selectedPart) ? part.label : part.kind==='router' ? '专家前馈 · 路由' : part.kind==='gate' || (mobile && part.kind==='mix')
        ? '前馈 · '+part.label : !isSelected && projection ? projection : part.label;
      labels.push({id:part.id,text,active:isSelected,lift: mobile && selectedPart ? (isSelected ? 38 : 18) : isSelected ? 21 : 9,
        position:[item.x+at[0],at[1]+.20,at[2]]});
    }
  }
  return labels.sort((a,b)=>Number(b.id===selected)-Number(a.id===selected) || Number(!!b.active)-Number(!!a.active));
}

const initialCamera = {position:[5,9,13] as Point3,near:.05,far:500};
const pixelRatio: [number,number] = [1.35,1.8];

const motionQuery = '(prefers-reduced-motion: reduce)';
function watchMotion(change: () => void) {
  const query = window.matchMedia?.(motionQuery);
  query?.addEventListener('change',change);
  return () => query?.removeEventListener('change',change);
}
function readMotion() { return window.matchMedia?.(motionQuery).matches ?? false; }
const paletteKey = 'glassbox.structure.palette';

export function StructureCanvas({structure,expandedStageId,selectedId,onPick,navigation,math,mathOpen,onMath}: Props) {
  const [available,setAvailable] = useState(availableWebGL);
  const [attempt,setAttempt] = useState(0), [reset,setReset] = useState(0);
  const [detailId,setDetailId] = useState<string | null>(null);
  const preview=math&&componentFormula(math);
  const [mathNight,setMathNight]=useState(true);
  const [mathRevision,resetMath]=useState(0);
  const [mobile,setMobile] = useState(false);
  const [overhead,setOverhead] = useState(false);
  const [dragMode,setDragMode] = useState<DragMode>('orbit');
  const gestures = useDragSurface();
  const [hoverId,setHoverId] = useState<string | null>(null);
  const panel = useRef<HTMLElement>(null);
  const [fullscreen,setFullscreen] = useState(false);
  const [screenError,setScreenError] = useState(false);
  const formulaButton=useRef<HTMLButtonElement>(null);
  const expandedMath=!!math && mathOpen;
  const mathKey=math && ('trace' in math?math.trace.trace_id:math.training.backward_id+'/'+math.phase);
  const closeMath=useCallback(()=>{
    onMath?.(false);
    requestAnimationFrame(()=>formulaButton.current?.focus({preventScroll:true}));
  },[onMath]);
  useEffect(()=>{if(!math&&mathOpen)onMath?.(false);},[math,mathOpen,onMath]);
  useLayoutEffect(()=>{
    if(!expandedMath||fullscreen||!panel.current)return;
    const bounds=panel.current.getBoundingClientRect();
    if(bounds.top<64||bounds.bottom>window.innerHeight-5)panel.current.scrollIntoView({block:'start'});
  },[expandedMath,fullscreen,mathKey]);
  useEffect(() => {
    const element = panel.current;
    if (!element) return;
    const sync = () => setFullscreen(document.fullscreenElement === element || !!element.popover);
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && element.popover) {
        element.hidePopover();
        element.removeAttribute('popover');
        setFullscreen(false);
      }
    };
    document.addEventListener('fullscreenchange',sync);
    document.addEventListener('keydown',escape);
    return () => {
      document.removeEventListener('fullscreenchange',sync);
      document.removeEventListener('keydown',escape);
    };
  },[]);
  async function toggleFullscreen() {
    const element = panel.current;
    if (!element) return;
    setScreenError(false);
    if (element.popover) {
      element.hidePopover();
      element.removeAttribute('popover');
      setFullscreen(false);
      return;
    }
    try {
      if (fullscreen) await document.exitFullscreen();
      else await element.requestFullscreen();
    } catch {
      // Some embedded browsers deny OS fullscreen. A top-layer popover keeps
      // the WebGL context and current selection while filling the window.
      if (!fullscreen && element.isConnected && element.showPopover) {
        element.popover = 'manual';
        element.showPopover();
        setFullscreen(true);
      } else setScreenError(true);
    }
  }
  const reducedMotion = useSyncExternalStore(watchMotion,readMotion,() => false);
  const [night,setNight] = useState(() => {
    try { return window.localStorage.getItem(paletteKey)==='night'; } catch { return false; }
  });
  const skin=expandedMath ? mathNight : night;
  function togglePalette() {
    if(expandedMath){setMathNight(!mathNight);return;}
    setNight(!night);
    try { window.localStorage.setItem(paletteKey,night ? 'paper' : 'night'); } catch { /* Private browsing. */ }
  }
  const overlay = useRef<HTMLDivElement>(null);
  const [host,setHost]=useState<HTMLDivElement|null>(null);
  const hover = useCallback((id:string | null)=>{
    setHoverId(id);
  },[]);
  const space = useMemo(()=>buildStructureSpace(structure,expandedStageId),[structure,expandedStageId]);
  const selectedPart = space.focus?.parts.find(p=>p.part.id===selectedId);
  const edges = selectedPart && space.focus ? space.focus.stage.edges : structure.edges;
  const showFlowKey = !!selectedPart || (!space.focus && selectedId !== null);
  const inbound = showFlowKey && edges.some(e=>e.to===selectedId && e.kind==='flow');
  const outbound = showFlowKey && edges.some(e=>e.from===selectedId && e.kind==='flow');
  const sameHeadBank = selectedPart?.part.kind === 'head' &&
    space.focus?.parts.some(({part}) => part.id === detailId && part.kind === 'head');
  const detail = detailId===selectedId || sameHeadBank ? selectedPart : undefined;
  useEffect(() => {
    if (!detail) setDetailId(null);
  },[detail]);
  const labels = useMemo(()=>{
    const list = labelsFor(space,selectedId,mobile);
    const focus = space.focus;
    const hovered = focus?.parts.find(p=>p.part.id===hoverId);
    if (focus && hovered && !mobile && !list.some(l=>l.id===hoverId)) {
      const {at,part}=hovered;
      list.push({id:part.id,text:part.label,position:[focus.x+at[0],at[1]+.20,at[2]],lift:21});
    }
    return list;
  },[space,selectedId,mobile,hoverId,preview]);
  const fail = useCallback(()=>setAvailable(false),[]);
  useLayoutEffect(()=>{
    const el=host;
    if(!el || !available) return;
    const measure = () => {if(el.clientWidth)setMobile(el.clientWidth < 590);};
    measure(); const observer = new ResizeObserver(measure); observer.observe(el);
    window.addEventListener('resize',measure);
    return ()=>{observer.disconnect();window.removeEventListener('resize',measure);};
  },[available,attempt,host]);
  const fallback=<div className={styles.fallback} role="status"><strong>三维画布暂不可用</strong>
    <span>可以通过结构导航进入任一层并查看模块。</span>
    <button onClick={()=>{setAvailable(availableWebGL());setAttempt(a=>a+1);}}>重试三维画布</button></div>;
  const tools=<div className={styles.tools}>
      <CameraGestures mode={dragMode} onMode={setDragMode} disabled={!available&&!expandedMath}/>
      <div className={styles.controls}>
        {!expandedMath && selectedPart && <button type="button" aria-pressed={!!detail} disabled={!available&&!expandedMath} aria-label="放大部件" title="放大部件"
          onClick={()=>setDetailId(detail ? null : selectedId)}><Focus size={16}/><span>放大部件</span></button>}
        {!expandedMath && <button type="button" aria-label="俯视模型" title={overhead ? '切回斜视' : '俯视模型，分辨并行支路'}
          aria-pressed={overhead} disabled={!available&&!expandedMath} onClick={()=>setOverhead(value=>!value)}>
          <PanelsTopLeft size={16}/><span>俯视</span>
        </button>}
        <button type="button" aria-label={expandedMath?"复位演算视角":"复位结构视角"} title="复位视角" disabled={!available&&!expandedMath}
          onClick={()=>{if(expandedMath){resetMath(n=>n+1);return;}setDetailId(null);setOverhead(false);setReset(n=>n+1);}}><RotateCcw size={16}/></button>
        <button type="button" aria-pressed={skin} aria-label="深色画布" disabled={!available&&!expandedMath} title={skin ? '切换到浅色画布' : '切换到深色画布'}
          onClick={togglePalette}>{skin ? <Sun size={16}/> : <Moon size={16}/>}</button>
        {(document.fullscreenEnabled || 'showPopover' in HTMLElement.prototype) && <button type="button" onClick={toggleFullscreen} disabled={!available && !fullscreen}
          title={fullscreen ? '退出全屏' : '全屏查看模型'} aria-label={fullscreen ? '退出全屏' : '全屏查看模型'}>
          {fullscreen ? <Minimize size={16}/> : <Maximize size={16}/>}
        </button>}
      </div></div>;
  return <section ref={panel} aria-label={structure.trainingPhase ? '训练结构三维画布' : '模型结构三维画布'} className={styles.canvasPanel}
    data-training-phase={structure.trainingPhase} data-palette={skin ? 'night' : 'paper'} data-math-open={expandedMath||undefined}
    data-compact-lesson={expandedMath&&!structure.trainingPhase||undefined}
    data-expanded-stage={expandedStageId ?? ''} data-selected-node={selectedId ?? ''} data-renderer={available?'webgl':'fallback'}>
    {expandedMath && math && <Suspense fallback={<p className={styles.fallback} role="status">正在打开三维运算…</p>}>
      <SpatialLesson key={mathKey} source={math} tools={tools} revision={mathRevision} dragMode={dragMode}
        night={mathNight} reducedMotion={reducedMotion} close={closeMath}/>
    </Suspense>}
    <div className={styles.toolbar}>
      {navigation ?? <span>{selectedPart ? '沿箭头查看输入与输出' : space.focus ? '点击部件查看上下游' : '点击一层，打开内部结构'}</span>}
      {math && <button ref={formulaButton} type="button" className={styles.mathButton} aria-label="3D 公式"
        title="在当前结构中分步观看运算" onClick={()=>onMath?.(true)}>
        <Sigma size={17}/>3D 公式
      </button>}
      {tools}
    </div>
    {screenError && <div role="status">当前窗口无法切换全屏，可拖动和缩放模型。</div>}
    {available ? <div className={styles.stage} ref={setHost} data-drag-mode={dragMode} data-pointing={!!hoverId || undefined} {...gestures}>
      <ReplayBoundary key={attempt} fallback={fallback} onFailure={fail}>
        <Canvas orthographic camera={initialCamera} shadows dpr={pixelRatio} frameloop="demand" fallback={fallback}>
          <StructureCamera space={space} revision={reset} part={detail} lost={fail} reducedMotion={reducedMotion} overhead={overhead}
            dragMode={dragMode} surface={host ?? undefined}/>
          <Machine space={space} structure={structure} selectedId={selectedId} onPick={onPick} onHover={hover} night={night} reducedMotion={reducedMotion}/>
          <LabelProjector labels={labels} overlay={overlay}/>
        </Canvas>
        <div ref={overlay} className={styles.labels}>
          <svg aria-hidden="true">{labels.map(l=><line key={l.id} data-picked={l.id===selectedId || undefined}/>)}</svg>
          {labels.map(l=><button key={l.id} type="button" tabIndex={-1} data-structure-label={l.id}
            data-world-position={l.position.join(',')} data-active={l.active || undefined} data-picked={l.id===selectedId || undefined}
            data-hover={l.id===hoverId || undefined}
            aria-label={l.id===selectedId&&preview?'演算'+l.text:l.text}
            title={l.id===selectedId&&preview?'点开这条公式的三维演示':undefined}
            onClick={()=>l.id===selectedId&&preview?onMath?.(true):onPick(l.id)}>
              {l.text}
              {l.id===selectedId&&preview&&<span className={styles.preview}>
                <KatexFormula latex={preview}/><Play size={12} fill="currentColor"/>
              </span>}
          </button>)}
        </div>
      </ReplayBoundary>
    </div> : fallback}
    <div className={styles.footer}>
      {(!space.focus || space.focus.stage.kind==='layer') && <>
        <span><i style={{background:colorFor('head')}}/>注意力</span>
        <span><i style={{background:colorFor('gate')}}/>前馈／专家</span>
      </>}
      {space.focus?.stage.kind==='loss' && <>
        {structure.trainingPhase!=='backward' && <span><i style={{background:colorFor('vocabulary')}}/>词表分数</span>}
        <span><i style={{background:colorFor('loss')}}/>训练损失</span>
      </>}
      {space.focus?.stage.kind==='optimizer' && <span><i style={{background:colorFor('gradient')}}/>梯度</span>}
      {inbound && <span><i className={styles.incoming}/>流入所选部件</span>}
      {outbound && <span><i className={styles.outgoing}/>从所选部件流出</span>}
      {structure.trainingPhase === 'backward' && <span><i style={{background:colorFor('gradient')}}/>反向梯度</span>}
      {(structure.trainingPhase === 'update' || space.focus?.stage.kind==='optimizer') && <span><i style={{background:colorFor('optimizer')}}/>参数更新</span>}
      {!space.focus && structure.stages.some(s=>s.kind==='layer' &&
        (s.parts.filter(p=>p.kind==='head').length>64 || s.parts.filter(p=>p.kind==='expert').length>64)) &&
        <span>超过 64 个头或专家的阵列在总览中合并为一个舱体</span>}
      {space.focus?.stage.edges.some(e=>e.kind==='residual') && <span><i className={styles.skip}/>残差旁路</span>}
      <small>{dragMode==='pan' ? '拖动平移 · Shift + 拖动旋转' : '左键旋转 · 右键平移'} · 滚轮缩放 · 双指移动或缩放</small>
    </div>
  </section>;
}

export default StructureCanvas;
