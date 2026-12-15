import { useLayoutEffect, useMemo, useRef } from 'react';
import { useThree } from '@react-three/fiber';
import {
  CanvasTexture, DataTexture, DataUtils, DirectionalLight, EquirectangularReflectionMapping,
  HalfFloatType, Object3D, PMREMGenerator, RGBAFormat, SRGBColorSpace,
} from 'three';
import { Plate } from './StructureParts';
import type { StructureSpace } from './structureSpace';

// A local HDR light rig. Bright strip panels alternate with black flags,
// so a convex lens, a planar window and a machined rim reflect different shapes.
function studioTexture() {
  const width = 512, height = 256;
  const pixels = new Uint16Array(width * height * 4);
  function panel(left:number, bottom:number, w:number, h:number, r:number, g:number, b:number) {
    const channels = [r,g,b,1].map(DataUtils.toHalfFloat);
    for (let y=bottom; y<bottom+h; y++) {
      for (let x=left; x<left+w; x++) pixels.set(channels,4*(y*width+x));
    }
  }
  panel(0,0,width,height,.024,.036,.070);
  panel(0,0,width,99,.18,.20,.25);
  panel(0,200,width,56,.26,.34,.52);
  panel(40,124,72,67,3.2,3.9,5.2);
  panel(118,124,6,67,5,6.1,8);
  panel(193,114,22,82,2.5,3.8,6);
  panel(254,179,137,23,2.1,2.3,2.65);
  panel(311,100,8,59,6.5,7.8,10);
  panel(408,127,59,75,7.5,7.1,6.5);
  panel(474,127,5,75,9.6,9.1,8.6);
  const texture = new DataTexture(pixels,width,height,RGBAFormat,HalfFloatType);
  texture.mapping = EquirectangularReflectionMapping;
  texture.needsUpdate = true;
  return texture;
}

function StudioReflections({night}: {night:boolean}) {
  const {gl,scene,invalidate} = useThree();
  useLayoutEffect(() => {
    const texture = studioTexture();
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
    scene.environmentIntensity = night ? .54 : .49;
    invalidate();
    return () => { scene.environmentIntensity = previousIntensity; };
  },[scene,night,invalidate]);
  return null;
}

function ContactShadow({width,depth,night}: {width:number; depth:number; night:boolean}) {
  const shadow = useMemo(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 512; canvas.height = 192;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.filter = 'blur(13px)';
    ctx.fillStyle = '#233253';
    ctx.fillRect(34,38,444,116);
    ctx.filter = 'blur(6px)';
    ctx.fillStyle = '#111e3a';
    ctx.fillRect(49,44,414,101);
    const texture = new CanvasTexture(canvas);
    texture.colorSpace = SRGBColorSpace;
    return texture;
  },[]);
  useLayoutEffect(() => () => { shadow?.dispose(); },[shadow]);
  if (!shadow) return null;
  return <mesh position={[0,-.35,.08]} rotation={[-Math.PI/2,0,0]} raycast={() => null}>
    <planeGeometry args={[width*1.17+.75,depth*1.84]}/>
    <meshBasicMaterial map={shadow} transparent opacity={night ? .69 : .29} depthWrite={false} toneMapped={false}/>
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
      color="#fff6e9" intensity={night ? 2.32 : 2.28} shadow-mapSize={[1024,1024]}
      shadow-camera-left={-span} shadow-camera-right={span} shadow-camera-top={span*.80}
      shadow-camera-bottom={-span*.80} shadow-camera-near={.1} shadow-camera-far={distance*3}
      shadow-normalBias={.018} shadow-bias={-.00025} shadow-autoUpdate={false}/>
  </>;
}

export function OpticalStudio({space,night}: {space:StructureSpace; night:boolean}) {
  return <>
    <StudioReflections night={night}/>
    <hemisphereLight args={[night ? '#adc6fa' : '#e0edff','#5d6688',night ? .37 : .47]}/>
    <KeyLight space={space} night={night}/>
    <directionalLight position={[3,2,-5]} intensity={night ? 2.62 : 1.36} color="#9dcaff"/>
    <ContactShadow width={space.width} depth={space.depth} night={night}/>
    <Plate w={space.width+.28} d={space.depth-.12} h={.16} at={[0,-.25,0]} color="#192e55"/>
    <Plate w={space.width+.45} d={space.depth} h={.08} at={[0,-.147,0]} color={night ? '#748fc3' : '#7c98bd'}/>
    <Plate w={space.width+.39} d={space.depth-.065} h={.085} at={[0,-.067,0]} color={night ? '#273650' : '#bdcde0'}/>
    {[-1,1].map(side => <group key={side} position={[0,.019,side*(space.depth/2-.17)]}>
      <mesh>
        <boxGeometry args={[space.width-.12,.019,.083]}/>
        <meshStandardMaterial color={night ? '#0d1b32' : '#6882a5'} metalness={.64} roughness={.18}/>
      </mesh>
      <mesh position={[0,.012,0]}>
        <boxGeometry args={[space.width-.20,.01,.024]}/>
        <meshBasicMaterial color={night ? '#71b8ff' : '#e1f5ff'} toneMapped={false}/>
      </mesh>
    </group>)}
  </>;
}
