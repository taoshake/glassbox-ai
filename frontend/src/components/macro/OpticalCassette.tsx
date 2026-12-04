import { useLayoutEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { CatmullRomCurve3, Group, MathUtils, Shape, Vector3 } from 'three';
import type { Point3 } from './cityLayout';
import type { Cassette } from './structureSpace';
import { ClosedBank, colorFor, Plate, StructureGlyph } from './StructureParts';

type CaseProps={item:Cassette;night?:boolean};

function Strip({at,span,color}: {at:Point3;span:Point3;color:string}) {
  return <mesh position={at}><boxGeometry args={span}/>
    <meshStandardMaterial color={color} roughness={.34} metalness={.32}/></mesh>;
}

export function CassetteBase({item,active=false,night=false}:CaseProps & {active?:boolean}) {
  const {width:w,depth:d}=item, layer=item.stage.kind==='layer';
  const front=d/2;
  return <>
    <Plate w={w-.035} d={d-.055} h={.10} at={[0,.02,0]} color={night?'#41485d':'#556078'}/>
    <Plate w={w} d={d} h={.14} at={[0,.109,0]}
      color={active?'#8772a4':night?'#6b7182':'#a39fa8'}/>
    <Plate w={w-.095} d={d-.10} h={.091} at={[0,.245,0]} color={night?'#a3a6ad':'#e4dfd8'}/>
    {layer && <Strip at={[0,.174,front-.006]} span={[w*.52,.043,.016]}
      color={active?'#f1d89a':night?'#aabfcb':'#4b617c'}/>}
    {!layer && <Strip at={[0,.278,front-.049]} span={[w*.53,.04,.021]}
      color={colorFor(item.stage.kind)}/>}
  </>;
}

function Bay({x,w,paper,band}: {x:number;w:number;paper:string;band:string}) {
  return <group position={[x,.337,0]}>
    <Plate w={w} d={4.45} h={.036} color={paper}/>
    {/* A single coloured inlay identifies the bay even below the components. */}
    <Strip at={[0,.039,2.15]} span={[w-.43,.018,.042]} color={band}/>
  </group>;
}

export function CassetteInterior({item,night=false}:CaseProps) {
  if(item.stage.kind==='layer') return <>
    <Bay x={-2.90} w={5.26} paper={night?'#849aad':'#d6e3ed'} band="#688eac"/>
    <Bay x={3.19} w={3.72} paper={night?'#b29a86':'#eddfcc'} band="#b77a4c"/>
  </>;
  const loss=item.stage.kind==='loss';
  return <Bay x={0} w={10.3} paper={loss?(night?'#b9a08c':'#eedfcd'):(night?'#8fa8a8':'#dce7e4')}
    band={loss?'#b77a4c':'#648a8b'}/>;
}

/** The cover is a rolled sheet with a curved shoulder and a solid cut edge.
 * Its shape is extruded across the width. Open cases keep a short rear section
 * of the cover so the wiring below the cutaway remains reachable. */
function Canopy({width,depth,night}: {width:number;depth:number;night:boolean}) {
  // Profile lies in the (local depth, height) plane. After rotating it about Y,
  // the extrusion axis becomes X and the rolled lip runs the width of the bay.
  const profile=useMemo(()=>{
    const d=depth, s=new Shape();
    s.moveTo(0,-.036);
    s.quadraticCurveTo(.025,.098,.20,.120);
    s.lineTo(d-.26,.120); s.quadraticCurveTo(d-.14,.120,d-.081,.043);
    s.lineTo(d,-.089); s.lineTo(d-.037,-.112);
    s.lineTo(d-.117,.017); s.quadraticCurveTo(d-.158,.074,d-.26,.074);
    s.lineTo(.20,.074); s.quadraticCurveTo(.079,.070,.047,-.05);
    s.closePath();
    return s;
  },[depth]);
  const clear=useMemo(()=>({depth:width,bevelEnabled:false,curveSegments:7}),[width]);
  const seal=useMemo(()=>({depth:Math.min(.045,width*.06),bevelEnabled:false,curveSegments:7}),[width]);
  return <>
    <mesh position={[width/2,0,0]} rotation={[0,-Math.PI/2,0]}>
      <extrudeGeometry args={[profile,clear]}/>
      <meshPhysicalMaterial color={night?'#82c9e1':'#72abc2'} transparent opacity={night?.22:.25}
        depthWrite={false} roughness={.12} clearcoat={1} clearcoatRoughness={.075}
        ior={1.52} specularIntensity={.92}/>
    </mesh>
    {[-1,1].map(side=><mesh key={side} position={[side*(width/2)-Math.min(.045,width*.06)*(side-1)/2,0,0]}
      rotation={[0,-Math.PI/2,0]} castShadow>
      <extrudeGeometry args={[profile,seal]}/>
      <meshPhysicalMaterial color={night?'#90bcce':'#8daebc'}
        roughness={.20} metalness={.31} clearcoat={.76}/>
    </mesh>)}
    <Strip at={[0,-.089,depth-.019]} span={[width,.029,.038]} color={night?'#9dbecb':'#8eaebe'}/>
  </>;
}

export function Lid({item,night=false,reducedMotion=false}:CaseProps & {reducedMotion?:boolean}) {
  const pivot=useRef<Group>(null);
  const invalidate=useThree(s=>s.invalidate);
  const desired=item.open?-1.02:0;
  useLayoutEffect(()=>{
    if(reducedMotion && pivot.current) pivot.current.rotation.x=desired;
    invalidate();
  },[desired,reducedMotion,invalidate]);
  useFrame((_,dt)=>{
    const group=pivot.current;
    if(!group || reducedMotion || Math.abs(desired-group.rotation.x)<.0003) return;
    group.rotation.x=MathUtils.damp(group.rotation.x,desired,13,Math.min(.08,dt));
    invalidate();
  });
  const width=item.width-.20, depth=item.open?1.45:item.depth-.29;
  return <group position={[0,item.open?.77:1.01,-item.depth/2+.16]}>
    {[-1,1].map(side=><mesh key={side} position={[side*width*.345,-.030,.026]} rotation={[0,0,Math.PI/2]}>
      <cylinderGeometry args={[.076,.076,Math.min(.38,width*.18),14]}/>
      <meshStandardMaterial color="#ad956f" roughness={.30} metalness={.47}/>
    </mesh>)}
    <group ref={pivot}><Canopy width={width} depth={depth} night={night}/></group>
  </group>;
}

function ShellRail({x,depth}: {x:number;depth:number}) {
  const shape=useMemo(()=>{
    const s=new Shape(), half=depth/2;
    // A milled cheek supports the lid at each end but leaves the centre open.
    s.moveTo(-half+.12,0);s.lineTo(half-.16,0);s.lineTo(half-.16,.17);
    s.quadraticCurveTo(half-.17,.225,half-.23,.22);
    s.lineTo(half*.65,.13);s.lineTo(-half*.62,.13);
    s.lineTo(-half+.155,.67);s.lineTo(-half+.12,.67);s.closePath();
    return s;
  },[depth]);
  const extrude=useMemo(()=>({depth:.045,bevelSize:.012,bevelThickness:.012,
    bevelEnabled:true,bevelSegments:2,curveSegments:4}),[]);
  return <mesh position={[x+.023,.342,0]} rotation={[0,-Math.PI/2,0]} castShadow>
    <extrudeGeometry args={[shape,extrude]}/>
    <meshStandardMaterial color="#75869a" metalness={.38} roughness={.34}/>
  </mesh>;
}

function ClosedGate({width}: {width:number}) {
  const paths=useMemo(()=>[-1,1].map(sign=>new CatmullRomCurve3([
    new Vector3(sign*width*.30,-.012,-.80),new Vector3(sign*width*.30,.045,-.48),
    new Vector3(sign*width*.24,.066,-.02),new Vector3(0,.08,.41),
  ])),[width]);
  return <>
    {paths.map((path,i)=><mesh key={i} castShadow><tubeGeometry args={[path,17,Math.min(.068,width*.085),8,false]}/>
      <meshPhysicalMaterial color={i?'#d7a672':'#b67542'} roughness={.3} metalness={.30} clearcoat={.55}/>
    </mesh>)}
    <group position={[0,.101,.50]}><StructureGlyph kind="mix" size={Math.min(.68,width*.83)}/></group>
  </>;
}

export function ClosedLayer({item,traced}:{item:Cassette;traced:boolean}) {
  const w=item.width;
  const heads=useMemo(()=>item.stage.parts.filter(p=>p.kind==='head'),[item.stage.parts]);
  const experts=useMemo(()=>item.stage.parts.filter(p=>p.kind==='expert'),[item.stage.parts]);
  return <>
    <Plate w={w*.421} d={2.28} h={.125} at={[-w*.219,.354,0]} color="#7995a9"/>
    <Plate w={w*.36} d={2.28} h={.125} at={[w*.233,.354,0]} color="#caab88"/>
    <group position={[-w*.219,.67,0]}>
      <ClosedBank members={heads} kind="heads" width={w*.388} traced={traced}/>
    </group>
    <group position={[w*.233,.62,0]}>
      {experts.length?<ClosedBank members={experts} kind="experts" width={w*.335} traced={traced}/>:
        <ClosedGate width={w*.335}/>}
    </group>
    <ShellRail x={-w/2+.094} depth={item.depth}/>
    <ShellRail x={w/2-.094} depth={item.depth}/>
  </>;
}
