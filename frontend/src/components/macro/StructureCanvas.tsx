import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentRef } from 'react';
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { Focus, RotateCcw } from 'lucide-react';
import { Group, MathUtils, OrthographicCamera, Vector3 } from 'three';
import { availableWebGL, ReplayBoundary } from '../micro/replay/ReplayOrbit';
import { LabelProjector, type SceneLabel } from './SceneLabels';
import { ClosedBank, colorFor, headColors, pigment, Plate, StructureGlyph } from './StructureParts';
import { buildStructureSpace, cameraFrame, type Cassette, type PlacedPart, type StructureSpace } from './structureSpace';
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

function CameraRig({space, revision, part, lost}: {space: StructureSpace; revision: number; part?: PlacedPart; lost: () => void}) {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const {camera, size, invalidate, gl} = useThree();
  useEffect(()=>{
    const handle = (event: Event) => {event.preventDefault(); lost();};
    gl.domElement.addEventListener('webglcontextlost',handle);
    return ()=>gl.domElement.removeEventListener('webglcontextlost',handle);
  },[gl,lost]);
  useLayoutEffect(()=>{
    if(!(camera instanceof OrthographicCamera) || !controls.current || size.width<=0 || size.height<=0) return;
    const shot = cameraFrame(space,size,part);
    const center = new Vector3(...shot.center);
    const distance = Math.max(space.width + space.depth,18);
    camera.far = distance * 6;
    camera.zoom = shot.zoom;
    camera.position.set(...shot.direction).normalize().multiplyScalar(distance).add(center);
    camera.lookAt(center);
    camera.updateProjectionMatrix();
    controls.current.target.copy(center);
    controls.current.minZoom = shot.zoom * .30;
    controls.current.maxZoom = shot.zoom * 10;
    controls.current.update();
    invalidate();
  },[camera,space,size.width,size.height,part,revision,invalidate]);
  return <OrbitControls ref={controls} makeDefault enableDamping={false}
    minPolarAngle={.08} maxPolarAngle={Math.PI * .48}/>;
}

function Lid({item}: {item: Cassette}) {
  const pivot = useRef<Group>(null);
  const invalidate = useThree(s=>s.invalidate);
  const desired = item.open ? -1.04 : 0;
  useFrame((_,dt)=>{
    const group = pivot.current;
    if(!group || Math.abs(desired - group.rotation.x) < .0003) return;
    group.rotation.x = MathUtils.damp(group.rotation.x, desired, 13, Math.min(.08,dt));
    invalidate();
  });
  // The cutaway raises the rear cover and removes its front wall. The chassis
  // and its input/output connectors stay attached to the rest of the model.
  const coverDepth = item.open ? 1.72 : item.depth - .22;
  return <group position={[0,item.open ? .83 : 1.16,-item.depth/2+.16]} ref={pivot}>
    <Plate w={item.width-.22} d={coverDepth} h={.07}
      at={[0,0,coverDepth/2]} color={pigment.shell} glass rim/>
  </group>;
}

function ClosedLayer({item, traced}: {item: Cassette; traced: boolean}) {
  const half = item.width / 2;
  const heads=useMemo(()=>item.stage.parts.filter(part=>part.kind==='head'),[item]);
  const experts=useMemo(()=>item.stage.parts.filter(part=>part.kind==='expert'),[item]);
  return <>
    {/* Fixed form factors represent attention and feed-forward assemblies. */}
    <Plate w={item.width*.41} d={2.28} h={.23} at={[-item.width*.235,.35,0]} color="#7596cb" rim/>
    <Plate w={item.width*.38} d={2.28} h={.23} at={[item.width*.225,.35,0]} color="#d29b7a" rim/>
    <group position={[-item.width*.235,.68,0]}>
      <ClosedBank members={heads} kind="heads" width={item.width*.36} traced={traced}/>
    </group>
    <group position={[item.width*.225,.68,0]}>
      {experts.length ? <ClosedBank members={experts} kind="experts" width={item.width*.33} traced={traced}/> :
        <group scale={[Math.min(1,item.width*.29),1,1]}>
          {/* Gate and up branches feed the single product junction. */}
          {[-1,1].map(i=><mesh key={i} position={[0,0,i*.25]} rotation={[0,i*.44,0]}>
            <boxGeometry args={[.73,.14,.17]}/><meshStandardMaterial color="#ad6b48" metalness={.22}/>
          </mesh>)}
          <mesh position={[.32,0,0]}><octahedronGeometry args={[.19,0]}/><meshStandardMaterial color={pigment.gold}/></mesh>
        </group>}
    </group>
    {[-1,1].map(side=><group key={side}>
      <mesh position={[side*(half-.12),.75,0]}><boxGeometry args={[.055,.80,item.depth-.27]}/>
        <meshPhysicalMaterial color="#c4c9ef" transparent opacity={.20} roughness={.16} depthWrite={false}/></mesh>
      {[-1,1].map(end=><mesh key={end} position={[side*(half-.13),.75,end*(item.depth/2-.17)]}>
        <cylinderGeometry args={[.049,.062,.82,8]}/><meshStandardMaterial color="#8d89ad" metalness={.4}/>
      </mesh>)}
    </group>)}
  </>;
}

function Casing({item, selectedId, pick, hover, traced}: {
  item: Cassette; selectedId: string | null; pick: (id: string) => void; hover: (id: string | null) => void; traced: boolean;
}) {
  const layer = item.stage.kind === 'layer';
  const links = useMemo(()=>layerWires(item,selectedId,traced),[item,selectedId,traced]);
  const activate = (event: ThreeEvent<MouseEvent>, id:string) => {
    if(event.delta>4) return;
    event.stopPropagation(); pick(id);
  };
  const point = (event: ThreeEvent<PointerEvent>, id:string) => {event.stopPropagation(); hover(id);};
  return <group position={[item.x,0,0]} name={'structure:'+item.stage.id} userData={{structureId:item.stage.id}}
    onClick={e=>activate(e,item.stage.id)} onPointerOver={e=>point(e,item.stage.id)} onPointerOut={()=>hover(null)}>
    <Plate w={item.width} d={item.depth} h={.19} at={[0,.04,0]} color={item.open || selectedId===item.stage.id ? '#726499':'#9893af'}/>
    <Plate w={item.width-.055} d={item.depth-.085} h={.10} at={[0,.22,0]} color={layer ? '#e5e2ef':'#e0dfed'} rim/>
    {layer || item.open ? <>
      {item.open ? <>
        {layer ? <>
          <Plate w={5.26} d={4.45} h={.045} at={[-2.90,.32,0]} color="#dae6f5"/>
          <Plate w={3.72} d={4.45} h={.045} at={[3.19,.32,0]} color="#f3e2d5"/>
        </> : <Plate w={10.3} d={4.45} h={.045} at={[0,.32,0]}
          color={item.stage.kind === 'loss' ? '#f4e6d8' : '#dce9ed'}/>}
        <StructureWires wires={links} onPick={pick}/>
        {item.parts.map(({part,at,size})=><group key={part.id} position={at}
          name={'structure:'+part.id} userData={{structureId:part.id}}
          onClick={e=>activate(e,part.id)} onPointerOver={e=>point(e,part.id)}>
          <StructureGlyph kind={part.kind} active={part.id===selectedId} inactive={traced && part.kind==='expert' && part.opIds.length===0}
            size={size} color={part.kind==='head' && part.kvHeadIndex!=null
              ? headColors[part.kvHeadIndex%headColors.length] : undefined}/>
        </group>)}
      </> : <ClosedLayer item={item} traced={traced}/>}
      <Lid item={item}/>
    </> : <group position={[0,.81,0]}>
      <StructureGlyph kind={item.stage.kind} active={item.stage.id===selectedId}
        size={item.stage.kind==='embedding' ? 1.50 : item.stage.kind==='vocabulary' ? 1.26 : 1.18}/>
    </group>}
  </group>;
}

function Machine({space, structure, selectedId, onPick, onHover}: {
  space: StructureSpace; structure: ModelStructure; selectedId: string | null;
  onPick: (id:string)=>void; onHover: (id:string | null)=>void;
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
      return [{from:endpoint(left,direction),to:endpoint(right,direction === 1 ? -1 : 1),targetId:edge.to,kind:edge.kind,
        active:left.stage.id===selectedId || right.stage.id===selectedId}];
    });
  },[structure,space,selectedId]);
  return <>
    <color attach="background" args={['#f6f5fa']}/>
    <ambientLight intensity={.76}/><hemisphereLight args={['#ffffff','#aea5c4',.98]}/>
    <directionalLight position={[-4,9,6]} intensity={2.15} color="#fffaf2"/>
    <directionalLight position={[5,4.5,-5]} intensity={1.22} color="#bed3ff"/>
    <Plate w={space.width+.4} d={space.depth} h={.15} at={[0,-.23,0]} color="#c8c4d8" rim/>
    <Plate w={space.width+.3} d={space.depth-.07} h={.09} at={[0,-.08,0]} color="#f4f2f8"/>
    {[-1,1].map(side=><mesh key={side} position={[0,.014,side*(space.depth/2-.14)]}>
      <boxGeometry args={[space.width-.04,.035,.072]}/><meshStandardMaterial color="#877ea8" metalness={.36} roughness={.28}/>
    </mesh>)}
    <StructureWires wires={wires} onPick={onPick}/>
    {space.cases.map(item=><Casing key={item.stage.id} item={item} selectedId={selectedId} pick={onPick} hover={onHover} traced={structure.hasTrace !== false}/>)}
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
    const selectedKind=item.parts.find(p=>p.part.id===selected)?.part.kind;
    const seen = new Set<string>();
    for(const {part,at} of item.parts) {
      const isSelected=part.id===selected;
      if (!isSelected && part.kind===selectedKind && (part.kind==='head' || part.kind==='expert')) continue;
      if(item.stage.kind === 'layer' && !isSelected && (!preferred.has(part.kind) || seen.has(part.kind))) continue;
      seen.add(part.kind);
      const projection = projectionSymbols[part.kind];
      const text = item.stage.kind !== 'layer' ? part.label : part.kind==='router' ? '专家前馈 · 路由' : part.kind==='gate' || (mobile && part.kind==='mix')
        ? '前馈 · '+part.label : !isSelected && projection ? projection : part.label;
      labels.push({id:part.id,text,active:isSelected,position:[item.x+at[0],at[1]+.20,at[2]]});
    }
  }
  return labels.sort((a,b)=>Number(b.id===selected)-Number(a.id===selected) || Number(!!b.active)-Number(!!a.active));
}

const initialCamera = {position:[5,9,13] as Point3,near:.05,far:500};

export function StructureCanvas({structure,expandedStageId,selectedId,onPick}: Props) {
  const [available,setAvailable] = useState(availableWebGL);
  const [attempt,setAttempt] = useState(0), [reset,setReset] = useState(0);
  const [detailId,setDetailId] = useState<string | null>(null);
  const [mobile,setMobile] = useState(false);
  const overlay = useRef<HTMLDivElement>(null), host = useRef<HTMLDivElement>(null);
  const hover = useCallback((id:string | null)=>{
    if (host.current) host.current.style.cursor = id ? 'pointer' : 'grab';
  },[]);
  const space = useMemo(()=>buildStructureSpace(structure,expandedStageId),[structure,expandedStageId]);
  const selectedPart = space.focus?.parts.find(p=>p.part.id===selectedId);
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
    data-training-phase={structure.trainingPhase}
    data-expanded-stage={expandedStageId ?? ''} data-selected-node={selectedId ?? ''} data-renderer={available?'webgl':'fallback'}>
    <div className={styles.toolbar}><span>{space.focus ? '点击剖面中的部件，查看它的作用。' : '点击外壳，打开内部结构。'}</span>
      <div className={styles.controls}>
        {selectedPart && <button type="button" aria-pressed={!!detail} disabled={!available}
          onClick={()=>setDetailId(detail ? null : selectedId)}><Focus size={13}/>放大部件</button>}
        <button type="button" aria-label="复位结构视角" disabled={!available}
          onClick={()=>{setDetailId(null);setReset(n=>n+1);}}><RotateCcw size={13}/>复位视角</button>
      </div></div>
    {available ? <div className={styles.stage} ref={host}>
      <ReplayBoundary key={attempt} fallback={fallback} onFailure={fail}>
        <Canvas orthographic camera={initialCamera} dpr={[1,1.6]} frameloop="demand" fallback={fallback}>
          <CameraRig space={space} revision={reset} part={detail} lost={fail}/>
          <Machine space={space} structure={structure} selectedId={selectedId} onPick={onPick} onHover={hover}/>
          <LabelProjector labels={labels} overlay={overlay}/>
        </Canvas>
        <div ref={overlay} className={styles.labels}>
          <svg aria-hidden="true">{labels.map(l=><line key={l.id}/>)}</svg>
          {labels.map(l=><button key={l.id} type="button" tabIndex={-1} data-structure-label={l.id}
            data-world-position={l.position.join(',')} data-active={l.active || undefined}
            onClick={()=>onPick(l.id)}>{l.text}</button>)}
        </div>
      </ReplayBoundary>
    </div> : fallback}
    <div className={styles.footer}>
      <span><i style={{background:colorFor('head')}}/>注意力</span>
      <span><i style={{background:colorFor('gate')}}/>前馈／专家</span>
      {structure.trainingPhase === 'backward' && <span><i style={{background:colorFor('gradient')}}/>反向梯度</span>}
      {structure.trainingPhase === 'update' && <span><i style={{background:colorFor('optimizer')}}/>参数更新</span>}
      {!space.focus && structure.stages.some(s=>s.kind==='layer' &&
        (s.parts.filter(p=>p.kind==='head').length>64 || s.parts.filter(p=>p.kind==='expert').length>64)) &&
        <span>超过 64 个头或专家的阵列在总览中合并为一个舱体</span>}
      {space.focus && <span><i className={styles.skip}/>残差旁路</span>}
      <small>拖动旋转 · 滚轮或双指缩放</small>
    </div>
  </section>;
}

export default StructureCanvas;
