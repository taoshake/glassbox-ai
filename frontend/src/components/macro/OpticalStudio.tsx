import { useLayoutEffect, useMemo, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import { CanvasTexture, DirectionalLight, EquirectangularReflectionMapping, Object3D, PMREMGenerator, SRGBColorSpace } from 'three';
import { Plate } from './StructureParts';
import type { StructureSpace } from './structureSpace';

// A small, original studio panorama supplies reflections in the curved glass
// and machined edges. It is generated locally, including in the desktop app.
function studioTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 128;
  const g = canvas.getContext('2d');
  if (!g) return null;
  const room = g.createLinearGradient(0,0,0,128);
  room.addColorStop(0,'#e4edff');
  room.addColorStop(.38,'#9ca2b6');
  room.addColorStop(.56,'#353b50');
  room.addColorStop(1,'#b6afa3');
  g.fillStyle = room;
  g.fillRect(0,0,256,128);
  g.fillStyle = '#fff5de';
  g.fillRect(28,19,40,43);
  g.fillStyle = '#f4fbff';
  g.fillRect(147,29,12,45);
  g.fillRect(163,29,5,45);
  const texture = new CanvasTexture(canvas);
  texture.mapping = EquirectangularReflectionMapping;
  texture.colorSpace = SRGBColorSpace;
  return texture;
}

function StudioReflections({night}: {night:boolean}) {
  const {gl,scene,invalidate} = useThree();
  useLayoutEffect(() => {
    const texture = studioTexture();
    if (!texture) return;
    const generator = new PMREMGenerator(gl);
    const target = generator.fromEquirectangular(texture);
    const previousMap = scene.environment;
    scene.environment = target.texture;
    texture.dispose();
    generator.dispose();
    invalidate();
    return () => { scene.environment = previousMap; target.dispose(); };
  },[gl,scene,invalidate]);
  useLayoutEffect(() => {
    const previousIntensity = scene.environmentIntensity;
    scene.environmentIntensity = night ? .69 : .88;
    invalidate();
    return () => { scene.environmentIntensity = previousIntensity; };
  },[scene,night,invalidate]);
  return null;
}

function ContactShadow({width,depth,night}: {width:number; depth:number; night:boolean}) {
  const shadow = useMemo(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 256; canvas.height = 96;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.filter = 'blur(8px)';
    ctx.fillStyle = '#1a182b';
    ctx.fillRect(12,15,232,66);
    const texture = new CanvasTexture(canvas);
    texture.colorSpace = SRGBColorSpace;
    return texture;
  },[]);
  useLayoutEffect(() => () => { shadow?.dispose(); },[shadow]);
  if (!shadow) return null;
  return <mesh position={[0,-.35,.15]} rotation={[-Math.PI/2,0,0]} raycast={() => null}>
    <planeGeometry args={[width*1.10+1,depth*1.54]}/>
    <meshBasicMaterial map={shadow} transparent opacity={night ? .77 : .32} depthWrite={false} toneMapped={false}/>
  </mesh>;
}

function KeyLight({space,night}: {space:StructureSpace; night:boolean}) {
  const light = useRef<DirectionalLight>(null);
  const target = useMemo(() => new Object3D(),[]);
  const invalidate = useThree(s=>s.invalidate);
  const center = space.focus?.x ?? 0;
  const span = (space.focus?.width ?? space.width)/2 + 2.5;
  const distance = Math.max(span,12);
  useLayoutEffect(() => {
    if (!light.current) return;
    target.position.set(center,0,0);
    target.updateMatrixWorld();
    // Only opaque, fixed parts cast this shadow. Picking or orbiting does not
    // change it, so the GPU can reuse the map throughout the interaction.
    light.current.shadow.needsUpdate = true;
    invalidate();
  },[space,center,target,invalidate]);
  return <>
    <primitive object={target}/>
    <directionalLight ref={light} target={target} castShadow position={[center-distance*.54,distance*.94,distance*.62]}
      color="#fff1dc" intensity={night ? 2.55 : 2.30} shadow-mapSize={[1024,1024]}
      shadow-camera-left={-span} shadow-camera-right={span} shadow-camera-top={span*.80}
      shadow-camera-bottom={-span*.80} shadow-camera-near={.1} shadow-camera-far={distance*3}
      shadow-normalBias={.018} shadow-bias={-.00025} shadow-autoUpdate={false}/>
  </>;
}

export function OpticalStudio({space,night}: {space:StructureSpace; night:boolean}) {
  return <>
    <StudioReflections night={night}/>
    <ambientLight intensity={night ? .24 : .32}/>
    <hemisphereLight args={[night ? '#d3dfff' : '#f4f7ff',night ? '#594b65' : '#a19696',night ? .78 : .90]}/>
    <KeyLight space={space} night={night}/>
    <directionalLight position={[3,3,-5]} intensity={night ? 2.8 : 1.68} color="#b5d6ff"/>
    <ContactShadow width={space.width} depth={space.depth} night={night}/>
    <Plate w={space.width+.42} d={space.depth} h={.16} at={[0,-.22,0]} color={night ? '#444960' : '#716c80'} rim/>
    <Plate w={space.width+.32} d={space.depth-.08} h={.09} at={[0,-.085,0]} color={night ? '#657084' : '#e4decd'}/>
    {[-1,1].map(side => <mesh key={side} position={[0,-.005,side*(space.depth/2-.16)]}>
      <boxGeometry args={[space.width-.08,.035,.046]}/>
      <meshStandardMaterial color={night ? '#9eacc9' : '#b29d7a'} metalness={.58} roughness={.30}/>
    </mesh>)}
  </>;
}
