import { useLayoutEffect, useMemo, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import { Edges } from '@react-three/drei';
import { Color, Object3D, type BufferGeometry, type InstancedMesh } from 'three';
import type { Point3 } from './cityLayout';
import type { StructureKind, StructurePart } from './structureTypes';
import { opticalForm, plateProfile, type Finish } from './opticalForms';

export const pigment = {
  edge:'#617fa3', blue:'#155dce', violet:'#5745ba',
  copper:'#d3651a', residual:'#ce4e1e',
};

export function colorFor(kind: StructureKind) {
  if(kind==='loss' || kind==='target') return '#d85919';
  if(kind==='gradient') return '#9942cc';
  if(kind==='optimizer' || kind==='moment' || kind==='weight') return '#098990';
  if(['inputNorm','postNorm','finalNorm','vocabulary','embedding'].includes(kind)) return pigment.violet;
  if(kind==='residual') return pigment.residual;
  if(['gate','up','mix','down','router','expert','combine','sampling'].includes(kind)) return pigment.copper;
  return pigment.blue;
}

export const headColors=['#145acd','#007fa2','#5e40c7','#2678c3'];
const finishes: Record<Finish,string>={
  body:pigment.blue, metal:'#516686', ivory:'#fffdf4', brass:'#ffb44c', optic:'#73deff',ink:'#091734',
};
const neutral=new Color('#a2b2ca');
const nightNeutral=new Color('#54627b'), sleeping=new Color('#979da6');

function finishColor(finish: Finish, body:string, inactive=false, subdued=false, night=false) {
  const c=new Color(finish==='body'||finish==='optic' ? body : finishes[finish]);
  if(finish==='optic') c.multiplyScalar(.72);
  if(inactive) c.lerp(sleeping,.91);
  if(subdued) c.lerp(night?nightNeutral:neutral,.58);
  return c;
}

function Surface({finish,color}:{finish:Finish;color:Color|string}) {
  if(finish==='optic') return <meshPhysicalMaterial color={color} roughness={.10} metalness={.32}
    ior={1.62} clearcoat={1} clearcoatRoughness={.067} iridescence={.32} iridescenceIOR={1.37}/>;
  if(finish==='body') return <meshPhysicalMaterial color={color} roughness={.32} metalness={.16}
    clearcoat={.44} clearcoatRoughness={.26}/>;
  if(finish==='brass' || finish==='metal') return <meshStandardMaterial color={color}
    roughness={finish==='brass'?.22:.30} metalness={finish==='brass'?.70:.62}/>;
  return <meshStandardMaterial color={color} roughness={.51} metalness={.065}/>;
}

interface GlyphProps {
  kind:StructureKind; partId?:string; active?:boolean; inactive?:boolean;
  subdued?:boolean; night?:boolean; size?:number; color?:string;
}

/** Geometry carries the role even when the whole branch is muted or unlit.
 * Each real part remains attached to its own pickable parent in the scene. */
export function StructureGlyph({kind,partId,active,inactive,subdued,night,size=1,color}: GlyphProps) {
  const shape=opticalForm(kind,partId);
  const body=color ?? colorFor(kind);
  return <group scale={size}>
    {shape.map(({finish,geometry})=>
      <mesh key={finish} geometry={geometry} castShadow receiveShadow>
        <Surface finish={finish} color={finishColor(finish,body,inactive,subdued,night)}/>
      </mesh>)}
    {active && <group position={[0,-.252,0]} rotation={[-Math.PI/2,0,0]}>
      <mesh>
        <ringGeometry args={[.425,.534,64]}/>
        <meshBasicMaterial color={night?'#ffe49a':'#6141cf'} toneMapped={false}/>
      </mesh>
      <mesh>
        <ringGeometry args={[.534,.564,64]}/>
        <meshBasicMaterial color="#ffffff" toneMapped={false}/>
      </mesh>
    </group>}
  </group>;
}

interface BankProps { members:StructurePart[]; kind:'heads'|'experts'; width:number; traced:boolean }

function InstancedFinish({members,kind,width,traced,geometry,finish}:BankProps & {
  geometry:BufferGeometry; finish:Finish;
}) {
  const ref=useRef<InstancedMesh>(null);
  const invalidate=useThree(s=>s.invalidate);
  useLayoutEffect(()=>{
    const mesh=ref.current;
    if(!mesh || !members.length) return;
    const count=members.length,depth=1.93;
    const cols=Math.max(1,Math.min(count,Math.round(Math.sqrt(count*width/depth))));
    const rows=Math.ceil(count/cols), dx=width/cols,dz=depth/rows;
    const stamp=new Object3D();
    stamp.scale.setScalar(Math.min(dx,dz,.81)*1.09);
    members.forEach((part,i)=>{
      const row=Math.floor(i/cols),col=i%cols;
      stamp.position.set((col-(cols-1)/2)*dx,0,(row-(rows-1)/2)*dz);
      stamp.updateMatrix();
      mesh.setMatrixAt(i,stamp.matrix);
      const isHead=kind==='heads';
      const tint=isHead?headColors[(part.kvHeadIndex??0)%headColors.length]:pigment.copper;
      mesh.setColorAt(i,finishColor(finish,tint,!isHead && traced && !part.opIds.length));
    });
    mesh.instanceMatrix.needsUpdate=true;
    if(mesh.instanceColor) mesh.instanceColor.needsUpdate=true;
    mesh.computeBoundingSphere();
    invalidate();
  },[members,kind,width,traced,finish,invalidate]);
  return <instancedMesh ref={ref} args={[geometry,undefined,members.length]} castShadow receiveShadow>
    <Surface finish={finish} color="#ffffff"/>
  </instancedMesh>;
}

/** Small configurations show every actual branch. Very large banks have one
 * housing in the overview; opening the layer still exposes every member. */
export function ClosedBank(props:BankProps) {
  if(!props.members.length) return null;
  const head=props.kind==='heads';
  if(props.members.length>64) return <Plate w={props.width} d={1.76} h={.13} color={head?pigment.blue:pigment.copper} rim/>;
  return <>{opticalForm(head?'head':'expert').map(section=>
    <InstancedFinish key={section.finish} {...section} {...props}/>)}</>;
}

/** Bottom face starts at at.y, including the bevel. The glazed lid has an
 * optical rim and clearcoat; its transparent face keeps the actual bank visible. */
export function Plate({w,d,h,at=[0,0,0],color,glass=false,rim=false}:{
  w:number;d:number;h:number;at?:Point3;color:string;glass?:boolean;rim?:boolean;
}) {
  const bevel=Math.min(.036,h*.23,w*.047,d*.047);
  const shape=useMemo(()=>plateProfile(w-2*bevel,d-2*bevel,Math.min(.19,w*.13,d*.13)),[w,d,bevel]);
  const settings=useMemo(()=>({depth:h-2*bevel,bevelThickness:bevel,bevelSize:bevel,
    bevelEnabled:true,bevelSegments:2,curveSegments:1}),[h,bevel]);
  return <mesh position={[at[0],at[1]+bevel,at[2]]} rotation={[-Math.PI/2,0,0]}
    castShadow={!glass} receiveShadow={!glass}>
    <extrudeGeometry args={[shape,settings]}/>
    {glass?<meshPhysicalMaterial color={color} transparent opacity={.255} depthWrite={false}
      roughness={.13} ior={1.52} clearcoat={1} clearcoatRoughness={.09} specularIntensity={.82}/>:
      <meshStandardMaterial color={color} roughness={.31} metalness={.22}/>}
    {rim && <Edges color={glass?'#899faa':pigment.edge} threshold={29}/>}
  </mesh>;
}
