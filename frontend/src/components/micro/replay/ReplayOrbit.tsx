import { Component, useEffect, useLayoutEffect, useRef, type ComponentRef, type ReactNode } from 'react';
import { useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import { OrthographicCamera } from 'three';
import { cameraFit, initialCameraPosition, type WorldPoint } from './replayGeometry';
import { cameraGestures, type DragMode } from '../../common/CameraGestures';

interface Pose { position: WorldPoint; target: WorldPoint; magnification: number }
let lastView: { traceId: string; pose: Pose } | undefined;

export class ReplayBoundary extends Component<{children: ReactNode; fallback: ReactNode; onFailure: () => void}, {failed: boolean}> {
  state = {failed: false};
  static getDerivedStateFromError() { return {failed: true}; }
  componentDidCatch() { this.props.onFailure(); }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}

export function availableWebGL() {
  if (typeof document === 'undefined' || typeof WebGL2RenderingContext === 'undefined') return false;
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
    return !!gl;
  } catch { return false; }
}

export function ReplayOrbit({traceId, reset, onLost, dragMode}: {traceId: string; reset: number; onLost: () => void; dragMode: DragMode}) {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const {camera, size, invalidate, gl} = useThree();
  const fit = cameraFit(size.width,size.height);
  const active = useRef<{traceId: string; reset: number; fit: number} | null>(null);

  useEffect(() => {
    const lost = (event: Event) => { event.preventDefault(); onLost(); };
    gl.domElement.addEventListener('webglcontextlost', lost);
    return () => gl.domElement.removeEventListener('webglcontextlost', lost);
  }, [gl, onLost]);

  useLayoutEffect(() => {
    if (!(camera instanceof OrthographicCamera) || !controls.current || fit <= 0) return;
    const previous = active.current;
    const sameView = previous?.traceId === traceId && previous.reset === reset;
    const saved = !previous && lastView?.traceId === traceId ? lastView.pose : undefined;
    if (sameView) {
      camera.zoom = camera.zoom / previous.fit * fit;
    } else {
      camera.position.set(...(saved?.position ?? initialCameraPosition));
      controls.current.target.set(...(saved?.target ?? [0, 0, 0] as WorldPoint));
      camera.zoom = (saved?.magnification ?? 1) * fit;
    }
    active.current = {traceId, reset, fit};
    camera.updateProjectionMatrix();
    controls.current.update();
    invalidate();
  }, [camera, traceId, reset, fit, invalidate]);

  return <OrbitControls ref={controls} makeDefault enableDamping={false} {...cameraGestures(dragMode)}
    minZoom={fit * .45} maxZoom={fit * 7} minPolarAngle={.08} maxPolarAngle={Math.PI * .87}
    onChange={() => {
      const current = active.current;
      if (!current || !controls.current || !(camera instanceof OrthographicCamera)) return;
      lastView = {traceId: current.traceId, pose: {
        position: camera.position.toArray(), target: controls.current.target.toArray(),
        magnification: camera.zoom / current.fit,
      }};
    }}/>;
}
