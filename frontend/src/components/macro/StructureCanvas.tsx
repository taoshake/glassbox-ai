import { useCallback, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { Canvas, type ThreeEvent } from '@react-three/fiber';
import { Focus, Moon, RotateCcw, Sun } from 'lucide-react';
import { availableWebGL, ReplayBoundary } from '../micro/replay/ReplayOrbit';
import { LabelProjector, type SceneLabel } from './SceneLabels';
import { colorFor, headColors, StructureGlyph } from './StructureParts';
import { CassetteBase, CassetteInterior, ClosedLayer, Lid } from './OpticalCassette';
import { OpticalStudio } from './OpticalStudio';
import { StructureCamera } from './StructureCamera';
import { buildStructureSpace, type Cassette, type StructureSpace } from './structureSpace';
import { layerWires, StructureWires } from './StructureWires';
import type { ModelStructure } from './structureTypes';
import type { Point3 } from './cityLayout';
import styles from './StructureCanvas.module.css';

interface Props {
  structure: ModelStructure;
  expandedStageId: string | null;
  selectedId: string | null;
  onPick: (id: string) => void;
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
          onClick={e=>activate(e,part.id)} onPointerOver={e=>point(e,part.id)}>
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

function Machine({space, structure, selectedId, onPick, onHover, night, reducedMotion}: {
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
}

const projectionSymbols: Record<string,string> = {query:'Q',key:'K',value:'V'};

function labelsFor(space: StructureSpace, selected: string | null, mobile: boolean): SceneLabel[] {
  const labels: SceneLabel[] = [];
  const maxStageLabels = mobile ? 5 : 10;
  const step = Math.ceil(space.cases.length / maxStageLabels);
  for(const [i,item] of space.cases.entries()) {
    if(!space.focus && i % step && i !== space.cases.length-1 && selected !== item.stage.id && item.stage.kind==='layer') continue;
    if(space.focus && !item.open && Math.abs(item.x-space.focus.x) > 9) continue;
    if(space.focus && !item.open && mobile) continue;
    const y = item.open ? 1.05 : item.stage.kind==='layer' ? 1.25 : .99;
    labels.push({id:item.stage.id,text:item.stage.label,position:[item.x,y,item.open ? -2.48 : -.41],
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
      labels.push({id:part.id,text,active:isSelected,lift: mobile && selectedPart ? (isSelected ? 38 : 18) : undefined,
        position:[item.x+at[0],at[1]+.20,at[2]]});
    }
  }
  return labels.sort((a,b)=>Number(b.id===selected)-Number(a.id===selected) || Number(!!b.active)-Number(!!a.active));
}

const initialCamera = {position:[5,9,13] as Point3,near:.05,far:500};

const motionQuery = '(prefers-reduced-motion: reduce)';
function watchMotion(change: () => void) {
  const query = window.matchMedia?.(motionQuery);
  query?.addEventListener('change',change);
  return () => query?.removeEventListener('change',change);
}
function readMotion() { return window.matchMedia?.(motionQuery).matches ?? false; }
const paletteKey = 'glassbox.structure.palette';

export function StructureCanvas({structure,expandedStageId,selectedId,onPick}: Props) {
  const [available,setAvailable] = useState(availableWebGL);
  const [attempt,setAttempt] = useState(0), [reset,setReset] = useState(0);
  const [detailId,setDetailId] = useState<string | null>(null);
  const [mobile,setMobile] = useState(false);
  const reducedMotion = useSyncExternalStore(watchMotion,readMotion,() => false);
  const [night,setNight] = useState(() => {
    try { return window.localStorage.getItem(paletteKey)==='night'; } catch { return false; }
  });
  function togglePalette() {
    setNight(!night);
    try { window.localStorage.setItem(paletteKey,night ? 'paper' : 'night'); } catch { /* Private browsing. */ }
  }
  const overlay = useRef<HTMLDivElement>(null), host = useRef<HTMLDivElement>(null);
  const hover = useCallback((id:string | null)=>{
    if (host.current) host.current.style.cursor = id ? 'pointer' : 'grab';
  },[]);
  const space = useMemo(()=>buildStructureSpace(structure,expandedStageId),[structure,expandedStageId]);
  const selectedPart = space.focus?.parts.find(p=>p.part.id===selectedId);
  const edges = selectedPart && space.focus ? space.focus.stage.edges : structure.edges;
  const showFlowKey = !!selectedPart || (!space.focus && selectedId !== null);
  const inbound = showFlowKey && edges.some(e=>e.to===selectedId && e.kind==='flow');
  const outbound = showFlowKey && edges.some(e=>e.from===selectedId && e.kind==='flow');
  const detail = detailId===selectedId ? selectedPart : undefined;
  const labels = useMemo(()=>labelsFor(space,selectedId,mobile),[space,selectedId,mobile]);
  const fail = useCallback(()=>setAvailable(false),[]);
  useLayoutEffect(()=>{
    const el=host.current;
    if(!el || !available) return;
    const measure = () => setMobile(el.clientWidth < 590);
    measure(); const observer = new ResizeObserver(measure); observer.observe(el);
    window.addEventListener('resize',measure);
    return ()=>{observer.disconnect();window.removeEventListener('resize',measure);};
  },[available,attempt]);
  const fallback=<div className={styles.fallback} role="status"><strong>三维画布暂不可用</strong>
    <span>可以通过结构导航进入任一层并查看模块。</span>
    <button onClick={()=>{setAvailable(availableWebGL());setAttempt(a=>a+1);}}>重试三维画布</button></div>;
  return <section aria-label={structure.trainingPhase ? '训练结构三维画布' : '模型结构三维画布'} className={styles.canvasPanel}
    data-training-phase={structure.trainingPhase} data-palette={night ? 'night' : 'paper'}
    data-expanded-stage={expandedStageId ?? ''} data-selected-node={selectedId ?? ''} data-renderer={available?'webgl':'fallback'}>
    <div className={styles.toolbar}><span>{selectedPart ? '沿箭头看输入来自哪里、结果送往哪里。' : space.focus ? '点击一个部件，查看它的上下游。' : '点击一层，打开内部结构。'}</span>
      <div className={styles.controls}>
        {selectedPart && <button type="button" aria-pressed={!!detail} disabled={!available}
          onClick={()=>setDetailId(detail ? null : selectedId)}><Focus size={13}/>放大部件</button>}
        <button type="button" aria-label="复位结构视角" disabled={!available}
          onClick={()=>{setDetailId(null);setReset(n=>n+1);}}><RotateCcw size={13}/>复位视角</button>
        <button type="button" aria-pressed={night} disabled={!available} title="切换三维画布配色"
          onClick={togglePalette}>{night ? <Sun size={13}/> : <Moon size={13}/>}深色画布</button>
      </div></div>
    {available ? <div className={styles.stage} ref={host}>
      <ReplayBoundary key={attempt} fallback={fallback} onFailure={fail}>
        <Canvas orthographic camera={initialCamera} shadows dpr={[1,1.6]} frameloop="demand" fallback={fallback}>
          <StructureCamera space={space} revision={reset} part={detail} lost={fail} reducedMotion={reducedMotion}/>
          <Machine space={space} structure={structure} selectedId={selectedId} onPick={onPick} onHover={hover} night={night} reducedMotion={reducedMotion}/>
          <LabelProjector labels={labels} overlay={overlay}/>
        </Canvas>
        <div ref={overlay} className={styles.labels}>
          <svg aria-hidden="true">{labels.map(l=><line key={l.id} data-picked={l.id===selectedId || undefined}/>)}</svg>
          {labels.map(l=><button key={l.id} type="button" tabIndex={-1} data-structure-label={l.id}
            data-world-position={l.position.join(',')} data-active={l.active || undefined} data-picked={l.id===selectedId || undefined}
            onClick={()=>onPick(l.id)}>{l.text}</button>)}
        </div>
      </ReplayBoundary>
    </div> : fallback}
    <div className={styles.footer}>
      <span><i style={{background:colorFor('head')}}/>注意力</span>
      <span><i style={{background:colorFor('gate')}}/>前馈／专家</span>
      {inbound && <span><i className={styles.incoming}/>流入所选部件</span>}
      {outbound && <span><i className={styles.outgoing}/>从所选部件流出</span>}
      {structure.trainingPhase === 'backward' && <span><i style={{background:colorFor('gradient')}}/>反向梯度</span>}
      {structure.trainingPhase === 'update' && <span><i style={{background:colorFor('optimizer')}}/>参数更新</span>}
      {!space.focus && structure.stages.some(s=>s.kind==='layer' &&
        (s.parts.filter(p=>p.kind==='head').length>64 || s.parts.filter(p=>p.kind==='expert').length>64)) &&
        <span>超过 64 个头或专家的阵列在总览中合并为一个舱体</span>}
      {space.focus?.stage.edges.some(e=>e.kind==='residual') && <span><i className={styles.skip}/>残差旁路</span>}
      <small>拖动旋转 · 滚轮或双指缩放</small>
    </div>
  </section>;
}

export default StructureCanvas;
