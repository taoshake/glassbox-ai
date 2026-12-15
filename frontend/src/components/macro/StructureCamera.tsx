import { useEffect, useLayoutEffect, useRef, type ComponentRef } from 'react';
import { OrbitControls } from '@react-three/drei';
import { useFrame, useThree } from '@react-three/fiber';
import { MathUtils, OrthographicCamera, Spherical, Vector3 } from 'three';
import { cameraFrame, type PlacedPart, type StructureSpace } from './structureSpace';
import { cameraGestures, type DragMode } from '../common/CameraGestures';

interface Shot {
  start: number;
  targetFrom: Vector3;
  targetTo: Vector3;
  orbitFrom: Spherical;
  orbitTo: Spherical;
  zoomFrom: number;
  zoomTo: number;
}

export function StructureCamera({space, revision, part, lost, reducedMotion, overhead, dragMode, surface}: {
  space: StructureSpace; revision: number; part?: PlacedPart; lost: () => void; reducedMotion: boolean; overhead: boolean;
  dragMode: DragMode; surface?: HTMLElement;
}) {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const {camera, size, invalidate, gl} = useThree();
  const shot = useRef<Shot | null>(null);
  const lastViewport = useRef('');
  const manual=useRef(false);
  const lastFrame=useRef<{key:string;zoom:number}|null>(null);
  const orbit = useRef(new Spherical());

  useEffect(() => {
    const handle = (event: Event) => { event.preventDefault(); lost(); };
    gl.domElement.addEventListener('webglcontextlost',handle);
    return () => gl.domElement.removeEventListener('webglcontextlost',handle);
  },[gl,lost]);

  useLayoutEffect(() => {
    const control = controls.current;
    if (!(camera instanceof OrthographicCamera) || !control || !size.width || !size.height) return;
    const frame = cameraFrame(space,size,part,overhead);
    const center = new Vector3(...frame.center);
    const distance = Math.max(space.width + space.depth,18);
    const offset = new Vector3(...frame.direction).normalize().multiplyScalar(distance);
    const viewportKey = size.width + '/' + size.height;
    const key=[revision,space.focus?.stage.id,part?.part.id,overhead,space.width,space.depth].join('/');
    const previous=lastFrame.current;
    lastFrame.current={key,zoom:frame.zoom};
    if(previous?.key!==key)manual.current=false;
    camera.far = distance * 6;
    control.minZoom = frame.zoom * .30;
    control.maxZoom = frame.zoom * 10;
    if (manual.current && previous) {
      // Opening the wide view or folding the navigator changes the viewport.
      // Keep the user's orbit and pan target while refitting the zoom.
      camera.zoom*=frame.zoom/previous.zoom;
      control.update();
    } else if (lastViewport.current !== viewportKey || reducedMotion) {
      shot.current = null;
      control.target.copy(center);
      camera.position.copy(center).add(offset);
      camera.zoom = frame.zoom;
      control.update();
    } else {
      const startOrbit = new Spherical().setFromVector3(camera.position.clone().sub(control.target));
      const endOrbit = new Spherical().setFromVector3(offset);
      const turn = endOrbit.theta - startOrbit.theta;
      endOrbit.theta = startOrbit.theta + Math.atan2(Math.sin(turn),Math.cos(turn));
      shot.current = { start:performance.now(), targetFrom:control.target.clone(), targetTo:center,
        orbitFrom:startOrbit, orbitTo:endOrbit, zoomFrom:camera.zoom, zoomTo:frame.zoom };
    }
    lastViewport.current = viewportKey;
    camera.updateProjectionMatrix();
    invalidate();
  },[camera,space,size.width,size.height,part,revision,reducedMotion,overhead,invalidate]);

  useFrame(() => {
    const move = shot.current, control = controls.current;
    if (!move || !control || !(camera instanceof OrthographicCamera)) return;
    const t = MathUtils.clamp((performance.now()-move.start)/440,0,1);
    const eased = t*t*(3-2*t);
    control.target.lerpVectors(move.targetFrom,move.targetTo,eased);
    const {orbitFrom:a, orbitTo:b} = move;
    orbit.current.set(MathUtils.lerp(a.radius,b.radius,eased),MathUtils.lerp(a.phi,b.phi,eased),MathUtils.lerp(a.theta,b.theta,eased));
    camera.position.setFromSpherical(orbit.current).add(control.target);
    camera.zoom = move.zoomFrom * (move.zoomTo/move.zoomFrom)**eased;
    camera.updateProjectionMatrix();
    control.update();
    if (t < 1) invalidate();
    else shot.current = null;
  },-1);

  return <OrbitControls ref={controls} makeDefault {...cameraGestures(dragMode)} domElement={surface}
    enableDamping={false} onStart={() => { shot.current = null;manual.current=true; }}
    minPolarAngle={.08} maxPolarAngle={Math.PI*.48}/>;
}
