import { useLayoutEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { CatmullRomCurve3, Color, Group, InstancedMesh, MathUtils, Object3D, Shape, Vector3 } from 'three';
import type { Point3 } from './cityLayout';
import type { Cassette } from './structureSpace';
import { ClosedBank, colorFor, Plate, StructureGlyph } from './StructureParts';

type CaseProps={item:Cassette;night?:boolean};

function Strip({at,span,color}: {at:Point3;span:Point3;color:string}) {
  return <mesh position={at}><boxGeometry args={span}/>
    <meshStandardMaterial color={color} roughness={.21} metalness={.40}/></mesh>;
}

export function CassetteBase({item,active=false,night=false}:CaseProps & {active?:boolean}) {
  const {width:w}=item, layer=item.stage.kind==='layer';
  const d=layer || item.open ? item.depth : Math.min(item.depth, w*.51 + 1.08);
  const front=d/2;
  return <>
    <Plate w={w-.14} d={d-.14} h={.105} at={[0,.018,0]} color="#13213b"/>
    <Plate w={w} d={d} h={.145} at={[0,.123,0]} color={active?'#425adb':night?'#29375a':'#526b91'}/>
    <Plate w={w-.045} d={d-.04} h={item.open ? .055 : .084} at={[0,.268,0]}
      color={night?'#35465f':layer?'#c5d9ec':'#d9e5f3'}/>
    <Strip at={[0,.198,front+.002]} span={[w*.60,.046,.017]}
      color={active?'#ffca61':layer?'#6fc6ff':colorFor(item.stage.kind)}/>
    {!layer && !item.open && <group position={[0,.353,0]}>
      <mesh position={[0,.028,0]}>
        <cylinderGeometry args={[w*.398,w*.42,.055,32]}/>
        <meshStandardMaterial color={night?'#10223b':'#879ab7'} metalness={.53} roughness={.22}/>
      </mesh>
      <mesh rotation={[-Math.PI/2,0,0]} position={[0,.058,0]}>
        <ringGeometry args={[w*.32,w*.35,48]}/>
        <meshStandardMaterial color={night?'#9ac9ff':'#edf6ff'} roughness={.18}/>
      </mesh>
    </group>}
  </>;
}

function Bay({x,w,paper,band}: {x:number;w:number;paper:string;band:string}) {
  return <group position={[x,.323,0]}>
    <Plate w={w} d={4.45} h={.023} color={band}/>
    <Plate w={w-.064} d={4.385} h={.026} at={[0,.023,0]} color={paper}/>
    <Strip at={[0,.05,2.107]} span={[w-.43,.01,.038]} color={band}/>
  </group>;
}

export function CassetteInterior({item,night=false}:CaseProps) {
  if(item.stage.kind==='layer') return <>
    <Bay x={-2.90} w={5.26} paper={night?'#264465':'#a9cdf3'} band="#3481d9"/>
    <Bay x={3.19} w={3.72} paper={night?'#503c35':'#ffdab1'} band="#d47629"/>
    <SocketShadows item={item}/>
  </>;
  const loss=item.stage.kind==='loss';
  return <>
    <Bay x={0} w={10.3} paper={loss?(night?'#503c35':'#ffdab1'):(night?'#203f51':'#b4d8df')}
      band={loss?'#d47629':'#328393'}/>
    <SocketShadows item={item}/>
  </>;
}

// Contact shadows are attached to sockets, so they do not change with the
// camera. One transparent draw call covers the whole open cassette.
function SocketShadows({item}:{item:Cassette}) {
  const ref=useRef<InstancedMesh>(null);
  const invalidate=useThree(s=>s.invalidate);
  useLayoutEffect(()=>{
    const mesh=ref.current;
    if(!mesh) return;
    const stamp=new Object3D();
    stamp.rotation.x=-Math.PI/2;
    item.parts.forEach(({at:[x,,z],size},i)=>{
      const onBay=item.stage.kind!=='layer' || (x>-5.53 && x<-.27) || (x>1.33 && x<5.05);
      stamp.position.set(x,onBay?.376:.327,z);
      stamp.scale.setScalar(size*1.26);
      stamp.updateMatrix();
      mesh.setMatrixAt(i,stamp.matrix);
    });
    mesh.instanceMatrix.needsUpdate=true;
    mesh.computeBoundingSphere();
    invalidate();
  },[item,invalidate]);
  return <instancedMesh ref={ref} args={[undefined,undefined,item.parts.length]} raycast={()=>null}>
    <planeGeometry/>
    <shaderMaterial transparent depthWrite={false}
      vertexShader={`
        varying vec2 vUv;
        void main() {
          vUv = uv - .5;
          gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.);
        }
      `}
      fragmentShader={`
        varying vec2 vUv;
        void main() {
          float distance = length(vUv);
          float shade = .23 * (1. - smoothstep(.05, .46, distance));
          gl_FragColor = vec4(.018,.042,.11,shade);
          #include <colorspace_fragment>
        }
      `}/>
  </instancedMesh>;
}

/** The cover is a rolled sheet with a curved shoulder and a solid cut edge.
 * Its shape is extruded across the width. Open cases keep a short rear section
 * of the cover so the wiring below the cutaway remains reachable. */
function Canopy({width,depth,night,open}: {width:number;depth:number;night:boolean;open:boolean}) {
  // Profile lies in the (local depth, height) plane. After rotating it about Y,
  // the extrusion axis becomes X and the rolled lip runs the width of the bay.
  const profile=useMemo(()=>{
    const d=depth, s=new Shape();
    s.moveTo(0,-.036);
    s.quadraticCurveTo(.025,.098,.20,.120);
    s.lineTo(d-.26,.120); s.quadraticCurveTo(d-.14,.120,d-.081,.043);
    s.lineTo(d,-.108);
    if(!open) {
      s.lineTo(d,-.545); s.lineTo(d-.055,-.545);
    }
    s.lineTo(d-.055,-.108);
    s.lineTo(d-.128,.008); s.quadraticCurveTo(d-.16,.058,d-.26,.058);
    s.lineTo(.20,.058); s.quadraticCurveTo(.079,.055,.054,-.05);
    s.closePath();
    return s;
  },[depth,open]);
  const clear=useMemo(()=>({depth:width,bevelEnabled:false,curveSegments:7}),[width]);
  const sealWidth=Math.min(.058,width*.065);
  const seal=useMemo(()=>({depth:sealWidth,bevelSize:.008,bevelThickness:.007,
    bevelSegments:2,curveSegments:7}),[sealWidth]);
  const glass=useMemo(()=>({
    bounds:{value:[width,depth]},
    tint:{value:new Color(night?'#3b9eff':'#388bfb')},
  }),[width,depth,night]);
  return <>
    <mesh position={[width/2,0,0]} rotation={[0,-Math.PI/2,0]}>
      <extrudeGeometry args={[profile,clear]}/>
      <shaderMaterial transparent depthWrite={false} uniforms={glass}
        vertexShader={canopyVertex} fragmentShader={canopyFragment}/>
    </mesh>
    {[-1,1].map(side=><mesh key={side} position={[side*(width/2-sealWidth/2)+sealWidth/2,0,0]}
      rotation={[0,-Math.PI/2,0]}>
      <extrudeGeometry args={[profile,seal]}/>
      <meshPhysicalMaterial color={night?'#5bbaff':'#2168ba'} roughness={.15} metalness={.45} clearcoat={1}/>
    </mesh>)}
    <Strip at={[0,open?-.116:-.546,depth-.027]} span={[width,.034,.058]} color={night?'#57c4ff':'#2364bd'}/>
    <Strip at={[0,-.023,.026]} span={[width,.034,.052]} color={night?'#77cdff':'#509ae8'}/>
  </>;
}

// Specular softbox reflections glide across a clear hood as the camera orbits.
// The edges are tinted by surface angle and by distance to the cut face.
const canopyVertex = `
  varying vec3 vNormalView;
  varying vec2 vSheet;
  void main() {
    vNormalView = normalMatrix * normal;
    vSheet = position.zx;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;
const canopyFragment = `
  uniform vec2 bounds;
  uniform vec3 tint;
  varying vec3 vNormalView;
  varying vec2 vSheet;
  void main() {
    vec3 n = normalize(vNormalView);
    float grazing = pow(1.0 - abs(n.z), 2.4);
    vec2 distanceToEdge = min(vSheet, bounds - vSheet);
    float edge = 1.0 - smoothstep(.018, .093, min(distanceToEdge.x, distanceToEdge.y));
    float panel = (vSheet.x - .51 * vSheet.y) / bounds.x + .24 * n.x + .1 * n.y;
    float reflection = 1.0 - smoothstep(.038, .095, abs(panel - .165));
    reflection += .82 * (1.0 - smoothstep(.004, .017, abs(panel - .027)));
    reflection += .41 * (1.0 - smoothstep(.07, .205, abs(panel - .77)));
    float specular = clamp(reflection + .4 * grazing, 0., 1.);
    vec3 surface = mix(tint, vec3(.87,.96,1.), specular);
    float opacity = .075 + .39 * edge + .20 * grazing + .23 * specular;
    gl_FragColor = vec4(surface, min(opacity, .87));
    #include <colorspace_fragment>
  }
`;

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
  return <group position={[0,item.open?.77:1.10,-item.depth/2+.16]}>
    {[-1,1].map(side=><mesh key={side} position={[side*width*.345,-.030,.026]} rotation={[0,0,Math.PI/2]}>
      <cylinderGeometry args={[.076,.076,Math.min(.38,width*.18),14]}/>
      <meshStandardMaterial color="#ad956f" roughness={.30} metalness={.47}/>
    </mesh>)}
    <group ref={pivot}><Canopy width={width} depth={depth} night={night} open={item.open}/></group>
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
    new Vector3(sign*width*.27,-.164,-.82),new Vector3(sign*width*.27,.095,-.54),
    new Vector3(sign*width*.23,.114,-.02),new Vector3(0,.13,.48),
  ])),[width]);
  return <>
    {paths.map((path,i)=><group key={i}>
      <mesh castShadow>
        <tubeGeometry args={[path,19,Math.min(.088,width*.1),12,false]}/>
        <meshPhysicalMaterial color={i?'#ff9c14':'#bc480c'} roughness={.25} metalness={.36} clearcoat={.65}/>
      </mesh>
      <mesh position={path.points[0]}>
        <cylinderGeometry args={[Math.min(.15,width*.15),Math.min(.17,width*.18),.085,12]}/>
        <meshStandardMaterial color="#854416" metalness={.5} roughness={.26}/>
      </mesh>
    </group>)}
    <group position={[0,.111,.56]}><StructureGlyph kind="mix" size={Math.min(.85,width*.85)}/></group>
  </>;
}

export function ClosedLayer({item,traced}:{item:Cassette;traced:boolean}) {
  const w=item.width;
  const heads=useMemo(()=>item.stage.parts.filter(p=>p.kind==='head'),[item.stage.parts]);
  const experts=useMemo(()=>item.stage.parts.filter(p=>p.kind==='expert'),[item.stage.parts]);
  return <>
    <Plate w={w*.421} d={2.47} h={.128} at={[-w*.219,.354,0]} color="#4176b8"/>
    <Plate w={w*.36} d={2.47} h={.128} at={[w*.233,.354,0]} color="#bb7234"/>
    <Plate w={w*.391} d={2.35} h={.048} at={[-w*.219,.482,0]} color="#96c7f2"/>
    <Plate w={w*.33} d={2.35} h={.048} at={[w*.233,.482,0]} color="#ffd398"/>
    <group position={[-w*.219,.723,0]}>
      <ClosedBank members={heads} kind="heads" width={w*.388} traced={traced}/>
    </group>
    <group position={[w*.233,.723,0]}>
      {experts.length?<ClosedBank members={experts} kind="experts" width={w*.335} traced={traced}/>:
        <ClosedGate width={w*.335}/>}
    </group>
    <ShellRail x={-w/2+.094} depth={item.depth}/>
    <ShellRail x={w/2-.094} depth={item.depth}/>
  </>;
}
