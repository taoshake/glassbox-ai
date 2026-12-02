import { useLayoutEffect, useMemo, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import { Edges } from '@react-three/drei';
import { Color, InstancedMesh, Object3D, Shape } from 'three';
import type { Point3 } from './cityLayout';
import type { StructureKind, StructurePart } from './structureTypes';

export const pigment = {
  ink: '#43436a', steel: '#8f8fa8', edge: '#7a7599', shell: '#adb6f8',
  blue: '#5d89d4', brightBlue: '#bce0ff', violet: '#9074d4',
  copper: '#d68953', gold: '#e8b062', residual: '#c97236', idle: '#bab8c5',
};

export function colorFor(kind: StructureKind) {
  if (kind === 'loss' || kind === 'target') return '#cd8755';
  if (kind === 'gradient') return '#9152bb';
  if (kind === 'optimizer' || kind === 'moment' || kind === 'weight') return '#54869b';
  if (['inputNorm','postNorm','finalNorm','vocabulary','embedding'].includes(kind)) return pigment.violet;
  if (kind === 'residual') return pigment.residual;
  if (['gate','up','mix','down','router','expert','combine','sampling'].includes(kind)) return pigment.copper;
  return pigment.blue;
}

export const headColors = ['#527ac2','#789bc7','#7873c5','#5688af'];

/** Miniature component silhouettes on the closed cassette. One instance per
 * real branch, up to 64; very large banks are drawn as one connected housing. */
export function ClosedBank({members, kind, width, traced}: {
  members: StructurePart[]; kind:'heads'|'experts'; width:number; traced:boolean;
}) {
  const mesh = useRef<InstancedMesh>(null);
  const invalidate = useThree(s=>s.invalidate);
  const count = members.length;
  const heads = kind === 'heads';
  useLayoutEffect(()=>{
    if (!mesh.current || !count || count > 64) return;
    const depth=1.98;
    const columns=Math.max(1, Math.min(count,Math.round(Math.sqrt(count*width/depth))));
    const rows=Math.ceil(count/columns);
    const dx=width/columns, dz=depth/rows, size=Math.min(dx,dz,heads ? .78 : .71)*.47;
    const obj=new Object3D(), color=new Color();
    members.forEach((part,i)=>{
      const col=i % columns, row=Math.floor(i / columns);
      obj.position.set((col-(columns-1)/2)*dx,0,(row-(rows-1)/2)*dz);
      obj.rotation.set(heads ? -Math.PI/2 : 0, heads ? 0 : Math.PI/6, 0);
      obj.scale.setScalar(size);
      obj.updateMatrix();
      mesh.current!.setMatrixAt(i,obj.matrix);
      const tint = heads ? headColors[(part.kvHeadIndex ?? 0) % headColors.length] :
        traced && !part.opIds.length ? pigment.idle : pigment.copper;
      mesh.current!.setColorAt(i,color.set(tint));
    });
    mesh.current.instanceMatrix.needsUpdate=true;
    if(mesh.current.instanceColor) mesh.current.instanceColor.needsUpdate=true;
    mesh.current.computeBoundingSphere();
    invalidate();
  },[heads,members,width,count,traced,invalidate]);
  if(!count) return null;
  if(count>64) return <Plate w={width} d={1.71} h={.16} color={heads ? pigment.blue : pigment.copper} rim/>;
  return <instancedMesh ref={mesh} args={[undefined,undefined,count]}>
    {heads ? <torusGeometry args={[.67,.20,6,16]}/> : <cylinderGeometry args={[.80,.88,.44,6]}/>}
    <meshStandardMaterial metalness={.22} roughness={.29}/>
  </instancedMesh>;
}

/** A machined outline with clipped corners for boards, optical plates and shells. */
export function Plate({ w, d, h, at = [0,0,0], color, glass = false, rim = false }: {
  w: number; d: number; h: number; at?: Point3; color: string; glass?: boolean; rim?: boolean;
}) {
  const shape = useMemo(() => {
    const s = new Shape(), x = w / 2, y = d / 2, cut = Math.min(.16, w / 6, d / 6);
    s.moveTo(-x + cut,-y); s.lineTo(x-cut,-y); s.lineTo(x,-y+cut); s.lineTo(x,y-cut);
    s.lineTo(x-cut,y); s.lineTo(-x+cut,y); s.lineTo(-x,y-cut); s.lineTo(-x,-y+cut); s.closePath();
    return s;
  }, [w,d]);
  const settings = useMemo(() => ({depth:h, bevelEnabled:false, curveSegments:1}), [h]);
  return <mesh position={at} rotation={[-Math.PI/2,0,0]}>
    <extrudeGeometry args={[shape,settings]} />
    {glass ? <meshPhysicalMaterial color={color} transparent opacity={.25} depthWrite={false}
      roughness={.12} metalness={.04} clearcoat={1} clearcoatRoughness={.10}/> :
      <meshStandardMaterial color={color} roughness={.42} metalness={.16}/>}
    {rim && <Edges color={glass ? '#837dc4' : pigment.edge} threshold={24} />}
  </mesh>;
}

function Ring({ at = [0,0,0], radius = .35, color, flat = false, tube = .073 }: {
  at?: Point3; radius?: number; color: string; flat?: boolean; tube?: number;
}) {
  return <mesh position={at} rotation={flat ? [-Math.PI/2,0,0] : [0,Math.PI/2,0]}>
    <torusGeometry args={[radius,tube,10,36]}/><meshPhysicalMaterial color={color} roughness={.22} metalness={.26} clearcoat={.65}/>
  </mesh>;
}

function Core({color, active = false, scale = 1}: {color: string; active?: boolean; scale?: number}) {
  return <mesh scale={scale}><octahedronGeometry args={[.35,0]}/>
    <meshPhysicalMaterial color={color} roughness={.16} clearcoat={1} clearcoatRoughness={.08} metalness={.14}
      emissive={active ? '#4d3ca6' : '#181530'} emissiveIntensity={active ? .32 : .07}/>
  </mesh>;
}

function Sheets({ color, count = 3, up = false }: {color: string; count?: number; up?: boolean}) {
  return <group rotation={up ? [0,0,-.48] : [0,0,0]}>
    {Array.from({length: count}, (_,i) => <Plate key={i} w={.91} d={.82} h={.075}
      at={[i*.04,-.19+i*.14,0]} color={i===0 ? color : '#bdb6e7'} glass={i===count-1} rim/>)}
  </group>;
}

function Splitter({ color, diverge }: {color: string; diverge: boolean}) {
  return <group rotation={[0, diverge ? 0 : Math.PI, 0]}>
    {[-1, 1].map(i => <mesh key={i} position={[.07,0,i*.15]} rotation={[0,-i*.4,0]}>
      <boxGeometry args={[.83,.20,.17]}/><meshStandardMaterial color={color} metalness={.22} roughness={.33}/>
    </mesh>)}
  </group>;
}

/** Shapes denote roles. Dimensions and surface relief are constant for each role. */
export function StructureGlyph({ kind, active, inactive = false, size = 1, color }: {
  kind: StructureKind; active?: boolean; inactive?: boolean; size?: number; color?: string;
}) {
  const tint = inactive ? pigment.idle : color ?? colorFor(kind);
  let form;
  switch (kind) {
    case 'loss': form = <><Ring radius={.39} color={tint}/><Core color={pigment.gold} scale={.64}/></>; break;
    case 'target': form = <><Ring radius={.38} color={tint}/><Ring radius={.18} color={tint}/></>; break;
    case 'optimizer': form = <><Ring flat radius={.43} color={tint}/><Splitter color={tint} diverge={false}/></>; break;
    case 'weight': form = <Sheets color={tint} count={3}/>; break;
    case 'moment': form = <><Ring radius={.32} at={[-.13,0,0]} color={tint}/><Ring radius={.32} at={[.13,0,0]} color={tint}/></>; break;
    case 'gradient': form = <group rotation={[0,0,Math.PI/2]}><mesh><coneGeometry args={[.26,.74,5]}/><meshStandardMaterial color={tint}/></mesh></group>; break;
    case 'embedding': form = <Sheets color={tint} count={4}/>; break;
    case 'vocabulary': form = <Sheets color={tint} count={4} up/>; break;
    case 'inputNorm': case 'postNorm': case 'finalNorm': form = <>
      <Ring at={[-.10,0,0]} color={tint}/><Ring at={[.12,0,0]} radius={.31} color="#c2b2e5" tube={.045}/>
    </>; break;
    case 'query': case 'key': case 'value': case 'attentionOutput': case 'down': case 'up':
      form = <group rotation={[0,0,-.22]}>{[-.14,.14].map((x,i) => <mesh key={x} position={[x,0,0]}>
        <boxGeometry args={[.12,.60,.8]}/>
        <meshPhysicalMaterial color={i ? tint : '#d7e0ef'} metalness={.1} roughness={.24}
          clearcoat={.7}/><Edges color={tint}/>
      </mesh>)}</group>; break;
    case 'head': form = <>
      <Ring at={[0,-.10,0]} color={tint} radius={.34} tube={.10} flat/>
      <mesh scale={[.31,.29,.31]}><sphereGeometry args={[1,14,8]}/>
        <meshPhysicalMaterial color={pigment.brightBlue} roughness={.15} clearcoat={1} metalness={.12}/>
      </mesh>
    </>; break;
    case 'residual': form = <>
      <mesh rotation={[0,Math.PI/6,0]}><cylinderGeometry args={[.42,.37,.24,6]}/><meshStandardMaterial color={tint}/></mesh>
      {[[.50,.07,.13],[.13,.07,.50]].map((s,i)=><mesh key={i} position={[0,.15,0]}>
        <boxGeometry args={s as Point3}/><meshStandardMaterial color="#fff8e5"/>
      </mesh>)}
    </>; break;
    case 'router': case 'combine': form = <Splitter color={tint} diverge={kind==='router'}/>; break;
    case 'gate': case 'mix': form = <>
      <Ring radius={.33} color={tint}/><Core color="#e8b77a" scale={.54}/>
    </>; break;
    case 'expert': form = <>
      <mesh rotation={[0,Math.PI/6,0]}><cylinderGeometry args={[.4,.45,.44,6]}/><meshStandardMaterial color={tint}/></mesh>
      <mesh position={[0,.245,0]}><cylinderGeometry args={[.26,.29,.07,6]}/><meshStandardMaterial color={inactive ? '#cccbd2':'#eed1a6'}/></mesh>
    </>; break;
    case 'sampling': form = <Core color={pigment.gold} scale={1.18} active={active}/>; break;
    default: form = <Core color={tint} scale={.72} active={active}/>;
  }
  return <group scale={size}>
    <Plate w={1.12} d={1.06} h={.08} at={[0,-.38,0]} color={active ? '#5846be' : inactive ? '#dad7df' : '#d2cfdd'}/>
    {form}
    {active && <Ring flat at={[0,-.27,0]} radius={.62} tube={.031} color="#5c49c9"/>}
  </group>;
}
