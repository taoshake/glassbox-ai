import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentRef, type RefObject } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { BufferAttribute, BufferGeometry, Color, DynamicDrawUsage, InstancedMesh, Object3D, OrthographicCamera, Vector3 } from 'three';
import { cameraGestures, useDragSurface, type DragMode } from '../common/CameraGestures';
import { availableWebGL, ReplayBoundary } from '../micro/replay/ReplayOrbit';
import { darkColors, lightColors, smooth, type Drawing, type Palette } from './drawing';
import { vectorScene, vectorFrame, focusFactor } from './vectorScene';
import { flowScene, rowGap } from './flowScene';
import type { Axis, Ink, LessonData, Point } from './spatialTypes';
import styles from './SpatialCanvas.module.css';

type Scene=LessonData['scene'];
const ratio:[number,number]=[1.3,1.85];
const cameraSettings={position:[0,0,20] as Point,near:.05,far:160};
const worldUp=new Vector3(0,1,0);
const forward:Point=[.13,.09,1];

function MathsCamera({scene,lessonKey,revision,mode,surface,lost,vertical,focus,onManual}:{
  scene:Scene;lessonKey:string;revision:number;mode:DragMode;surface?:HTMLElement;lost:()=>void;
  vertical:number;focus:number;onManual:()=>void;
}){
  const controls=useRef<ComponentRef<typeof OrbitControls>>(null);
  const {size,camera,gl,invalidate}=useThree();
  const previous=useRef<{id:string;zoom:number;w:number;h:number}|null>(null);
  const moved=useRef(false);
  const {width,height,direction,target}=useMemo(()=>scene.kind==='flow'
    ? {width:15.8,height:Math.max(4.35,scene.indices.length*rowGap(scene.indices.length,vertical)+1.5),direction:forward,target:new Vector3()}
    : vectorFrame(scene,focus),[scene,vertical,focus]);
  const fit=Math.min((size.width-12)/width,(size.height-12)/height);
  const id=lessonKey+'/'+revision;
  useLayoutEffect(()=>{
    const c=controls.current;
    if(!c || !(camera instanceof OrthographicCamera) || fit<=0)return;
    const last=previous.current;
    if(!last||last.id!==id)moved.current=false;
    if(!moved.current){
      c.target.copy(target);
      camera.position.set(...direction).normalize().multiplyScalar(22).add(target);
      camera.zoom=fit;
    }else if(last && (last.w!==size.width || last.h!==size.height)){
      camera.zoom*=fit/last.zoom;
    }
    previous.current={id,zoom:fit,w:size.width,h:size.height};
    camera.updateProjectionMatrix();
    c.update();invalidate();
  },[id,fit,camera,invalidate,direction,target,size.width,size.height]);
  useEffect(()=>{
    const onLost=(event:Event)=>{event.preventDefault(); lost();};
    gl.domElement.addEventListener('webglcontextlost',onLost);
    return ()=>gl.domElement.removeEventListener('webglcontextlost',onLost);
  },[gl,lost]);
  return <OrbitControls ref={controls} makeDefault enableDamping={false} domElement={surface} {...cameraGestures(mode)}
    onStart={()=>{moved.current=true;onManual();}}
    minZoom={Math.max(1,fit*.36)} maxZoom={fit*6}
    minAzimuthAngle={scene.kind==='flow'?-.64:-Infinity} maxAzimuthAngle={scene.kind==='flow'?.58:Infinity}
    minPolarAngle={scene.kind==='flow'?.99:.08} maxPolarAngle={scene.kind==='flow'?2.08:Math.PI-.08}/>;
}

function Primitives({drawing,palette}:{drawing:Drawing;palette:Palette}) {
  const shafts=useRef<InstancedMesh>(null),tips=useRef<InstancedMesh>(null),balls=useRef<InstancedMesh>(null);
  const invalidate=useThree(s=>s.invalidate);
  // Use the same two GPU buffers when scrubbing and replaying. A moving
  // dashed projection can change the number of visible segments every frame.
  const lines=useMemo(()=>{
    const geometry=new BufferGeometry();
    for(const attr of ['position','color'])geometry.setAttribute(attr,
      new BufferAttribute(new Float32Array(6*2048),3).setUsage(DynamicDrawUsage));
    return geometry;
  },[]);
  useEffect(()=>()=>lines.dispose(),[lines]);
  const inks=useMemo(()=>Object.fromEntries(Object.entries(palette).map(([k,v])=>[k,new Color(v)])),[palette]);
  const painted=useRef<{drawing:Drawing;palette:Palette;pen:number}|null>(null);
  useLayoutEffect(()=>{invalidate();},[drawing,palette,invalidate]);
  useFrame(({camera})=>{
    const stem=shafts.current,tip=tips.current,sphere=balls.current;
    if(!stem||!tip||!sphere)return;
    // Keep the same arrowhead and point sizes on screen when zooming in.
    // Otherwise several tiny contributions become one large ball of colour.
    const pen=Math.min(1,72/camera.zoom);
    if(painted.current?.drawing===drawing && painted.current.palette===palette && painted.current.pen===pen)return;
    painted.current={drawing,palette,pen};
    stem.count=tip.count=sphere.count=0;
    const object=new Object3D(),v=new Vector3(),start=new Vector3(),c=new Color(),base=inks.background;
    const pos=lines.getAttribute('position'),colors=lines.getAttribute('color');
    let count=0;
    const add=(mesh:InstancedMesh,ink:Ink,strength:number)=>{
      object.updateMatrix();
      mesh.setMatrixAt(mesh.count,object.matrix);
      c.copy(base).lerp(inks[ink],strength);
      mesh.setColorAt(mesh.count++,c);
    };
    const end=new Vector3();
    for(const [i,{a,b,radius,ink,strength,cone}] of drawing.strokes.entries()){
      if(!strength)continue;
      if(!radius){
        c.copy(base).lerp(inks[ink],strength);
        pos.setXYZ(count,...a);
        pos.setXYZ(count+1,...b);
        colors.setXYZ(count,c.r,c.g,c.b);
        colors.setXYZ(count+1,c.r,c.g,c.b);
        count+=2;
        continue;
      }
      start.set(...a);
      end.set(...b);
      if(cone)start.lerp(end,1-pen);
      else if(drawing.strokes[i+1]?.cone)end.lerp(v.set(...drawing.strokes[i+1].b),1-pen);
      v.copy(end).sub(start);
      const size=v.length();
      if(!size)continue;
      object.position.copy(start).addScaledVector(v,.5);
      object.scale.set(radius*pen,size,radius*pen);
      object.quaternion.setFromUnitVectors(worldUp,v.normalize());
      add(cone?tip:stem,ink,strength);
    }
    lines.setDrawRange(0,count);
    pos.needsUpdate=colors.needsUpdate=true;
    object.quaternion.identity();
    for(const {at,ink,radius,strength} of drawing.dots){
      object.position.set(...at);
      object.scale.setScalar(radius*pen);
      add(sphere,ink,strength);
    }
    for(const mesh of [stem,tip,sphere]){
      mesh.instanceMatrix.needsUpdate=true;
      if(mesh.instanceColor)mesh.instanceColor.needsUpdate=true;
    }
  });
  return <>
    <ambientLight intensity={2.15}/>
    <directionalLight position={[-2,6,4]} intensity={1.8}/>
    <lineSegments frustumCulled={false} renderOrder={-2} geometry={lines}>
      <lineBasicMaterial vertexColors toneMapped={false} depthWrite={false}/>
    </lineSegments>
    <instancedMesh ref={shafts} args={[undefined,undefined,256]} frustumCulled={false}>
      <cylinderGeometry args={[1,1,1,16]}/><meshPhongMaterial toneMapped={false} shininess={28} specular="#354355"/>
    </instancedMesh>
    <instancedMesh ref={tips} args={[undefined,undefined,24]} frustumCulled={false}>
      <coneGeometry args={[1,1,24]}/><meshPhongMaterial toneMapped={false} shininess={30} specular="#364454"/>
    </instancedMesh>
    <instancedMesh ref={balls} args={[undefined,undefined,160]} frustumCulled={false}>
      <sphereGeometry args={[1,14,10]}/><meshBasicMaterial toneMapped={false}/>
    </instancedMesh>
  </>;
}

type Rect={x:number;y:number;w:number;h:number};
const overlaps=(a:Rect,b:Rect)=>a.x<b.x+b.w+3&&a.x+a.w+3>b.x&&a.y<b.y+b.h+3&&a.y+a.h+3>b.y;

/** A single React root owns all text. Project the anchors through the real
 * camera after OrbitControls has updated, including while the clock is paused. */
function Labels({drawing,overlay,flow}:{drawing:Drawing;overlay:RefObject<HTMLDivElement|null>;flow:boolean}){
  const v=useMemo(()=>new Vector3(),[]);
  useFrame(({camera,size})=>{
    const root=overlay.current;
    if(!root || root.children.length!==drawing.labels.length+1)return;
    camera.updateMatrixWorld();
    const screen=(point:Point)=>{
      v.set(...point).project(camera);
      return {x:(1+v.x)*size.width/2,y:(1-v.y)*size.height/2};
    };
    const used:Rect[]=[];
    // Keep text away from shafts and arrowheads, especially when a small
    // contribution and the final weighted sum end at almost the same place.
    if(!flow) for(const stroke of drawing.strokes) {
      if(stroke.radius<.02)continue;
      const a=screen(stroke.a),b=screen(stroke.b);
      const length=Math.hypot(a.x-b.x,a.y-b.y);
      const samples=Math.max(1,Math.min(100,Math.ceil(length/9)));
      for(let i=0;i<=samples;i++)used.push({
        x:a.x+(b.x-a.x)*i/samples-5,y:a.y+(b.y-a.y)*i/samples-5,w:10,h:10,
      });
    }
    const slots=drawing.labels.map((c,i)=>{
      const el=root.children[i+1] as HTMLElement;
      return {el,c,i,w:el.offsetWidth,h:el.offsetHeight};
    });
    if(!flow)slots.sort((a,b)=>Number(b.c.role==='term')-Number(a.c.role==='term')||Number(b.c.hot??false)-Number(a.c.hot??false));
    for(const {el,c,i,w,h} of slots){
      const anchor=screen(c.at);
      const line=root.children[0].children[i] as SVGLineElement;
      const start=c.anchor && screen(c.anchor);
      const dx=start?anchor.x-start.x:0,dy=start?anchor.y-start.y:0;
      const dir=dx<0?-1:1;
      const dist=Math.max(1,Math.hypot(dx,dy));
      const mx=start?dx/dist*(14+w/2):0,my=start?dy/dist*(15+h/2):0;
      const offsets=start?[[mx,my],[dir*(16+w/2),0],[0,-h-9],[0,h+9],[-dir*(w/2+16),0],
        [dir*(w/2+14),-h-6],[dir*(w/2+14),h+8],[-dir*(w/2+14),-h-6],[-dir*(w/2+14),h+8],
        [0,2*h+14],[0,-2*h-14],[dir*(w/2+20),2*h+14],[-dir*(w/2+20),-2*h-14]]:[[0,0]];
      let pos:Rect|undefined;
      if(anchor.x>=0 && anchor.x<=size.width && anchor.y>=0 && anchor.y<=size.height)for(const [u,b] of offsets){
        const rect={x:Math.round(anchor.x+u-w/2+(c.dx??0)),y:Math.round(anchor.y+b-h/2+(c.dy??0)),w,h};
        if(!flow && (rect.x<0||rect.x+w>size.width||rect.y<0||rect.y+h>size.height||used.some(o=>overlaps(o,rect))))continue;
        pos=rect;break;
      }
      el.style.visibility=pos?'visible':'hidden';
      line.style.visibility=pos&&start?'visible':'hidden';
      if(!pos)continue;
      if(!flow)used.push(pos);
      el.style.transform='translate('+pos.x+'px,'+pos.y+'px)';
      if(start){
        line.setAttribute('x1',String(anchor.x));line.setAttribute('y1',String(anchor.y));
        line.setAttribute('x2',String(Math.min(pos.x+w,Math.max(pos.x,anchor.x))));
        line.setAttribute('y2',String(Math.min(pos.y+h,Math.max(pos.y,anchor.y))));
      }
    }
  });
  return null;
}

export function SpatialCanvas({scene,lessonKey,time,night,dragMode,revision,choose,follow,onManual}:{
  scene:Scene;lessonKey:string;time:number;night:boolean;dragMode:DragMode;revision:number;choose:(axis:Axis,index:number)=>void;
  follow:boolean;onManual:()=>void;
}){
  const gestures=useDragSurface();
  const [live,setLive]=useState(availableWebGL);
  const [attempt,setAttempt]=useState(0);
  const [host,setHost]=useState<HTMLDivElement|null>(null);
  const lost=useCallback(()=>setLive(false),[]);
  const overlay=useRef<HTMLDivElement>(null);
  const palette=night?darkColors:lightColors;
  const [vertical,setVertical]=useState(1);
  useLayoutEffect(()=>{
    if(!host||scene.kind!=='flow')return;
    const resize=()=>setVertical(Math.max(1,Math.min(1.75,host.clientHeight/Math.max(1,host.clientWidth)*2.55)));
    resize();
    const observer=new ResizeObserver(resize);
    observer.observe(host);
    return ()=>observer.disconnect();
  },[host,scene.kind]);
  const drawing=useMemo(()=>scene.kind==='vectors'?vectorScene(scene,time,follow):flowScene(scene,time,vertical),[scene,time,vertical,follow]);
  const focus=follow&&scene.kind==='vectors'&&scene.mode==='weight'&&focusFactor(scene)>1?smooth(time,.47,.63):0;
  const fallback=<div role="status" className={styles.fallback}>三维画布暂不可用。公式、阶段说明和实测读数仍可查看。
    <button type="button" onClick={()=>{setLive(availableWebGL());setAttempt(x=>x+1);}}>重试三维运算</button></div>;
  return <div ref={setHost} {...gestures} className={styles.world} data-drag-mode={dragMode} data-geometry={scene.kind}
    aria-label="三维运算画布" data-webgl={live}>
    {live?<ReplayBoundary key={attempt} fallback={fallback} onFailure={lost}>
      <Canvas orthographic frameloop="demand" camera={cameraSettings} dpr={ratio} fallback={fallback}>
        <MathsCamera scene={scene} lessonKey={lessonKey} revision={revision} mode={dragMode} surface={host??undefined} lost={lost}
          vertical={vertical} focus={focus} onManual={onManual}/>
        <Primitives drawing={drawing} palette={palette}/>
        <Labels drawing={drawing} overlay={overlay} flow={scene.kind==='flow'}/>
      </Canvas>
      <div ref={overlay} className={styles.overlay}>
        <svg aria-hidden="true">{drawing.labels.map((l,i)=><line key={i} stroke={palette[l.ink]}/>)}</svg>
        {drawing.labels.map((l,i)=>{
          const props={'data-role':l.role,'data-active':l.hot||undefined,'data-mask':l.marked||undefined,
            style:{color:palette[l.ink],opacity:l.opacity}};
          return l.jump?<button type="button" tabIndex={-1} key={i} {...props}
            onClick={()=>choose(l.jump!.axis,l.jump!.index)}>{l.text}</button>:<span key={i} {...props}>{l.text}</span>;
        })}
      </div>
    </ReplayBoundary>:fallback}
  </div>;
}
