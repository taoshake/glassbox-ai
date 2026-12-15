import { useRef, type MouseEvent, type PointerEvent } from 'react';
import { Move, Orbit } from 'lucide-react';
import { MOUSE, TOUCH } from 'three';
import styles from './CameraGestures.module.css';

export type DragMode = 'orbit' | 'pan';

// OrbitControls already inverts LEFT while Shift is held. Right and middle
// always pan, even after switching the primary gesture. Wheel still zooms.
const bindings = (pan: boolean) => ({
  enablePan: true, screenSpacePanning: true,
  mouseButtons: { LEFT: pan ? MOUSE.PAN : MOUSE.ROTATE, MIDDLE: MOUSE.PAN, RIGHT: MOUSE.PAN },
  touches: { ONE: pan ? TOUCH.PAN : TOUCH.ROTATE, TWO: TOUCH.DOLLY_PAN },
});
const controls = {orbit: bindings(false), pan: bindings(true)};
export function cameraGestures(mode: DragMode) { return controls[mode]; }

export function CameraGestures({mode, onMode, disabled}: {
  mode: DragMode; onMode: (mode: DragMode) => void; disabled?: boolean;
}) {
  return <div className={styles.group} role="group" aria-label="拖动方式">
    <button type="button" aria-label="旋转" title="左键或单指旋转，按住 Shift 临时平移"
      aria-pressed={mode==='orbit'} disabled={disabled} onClick={()=>onMode('orbit')}>
      <Orbit size={15}/><span>旋转</span>
    </button>
    <button type="button" aria-label="平移" title="左键或单指平移，按住 Shift 临时旋转"
      aria-pressed={mode==='pan'} disabled={disabled} onClick={()=>onMode('pan')}>
      <Move size={15}/><span>平移</span>
    </button>
  </div>;
}

/** Also protect projected HTML labels and drags that end back at the start. */
export function useDragSurface() {
  const start = useRef<{x:number; y:number; pointer:number; moved:boolean} | null>(null);
  return {
    onPointerDownCapture(e: PointerEvent) {
      if (!e.isPrimary && start.current) start.current.moved=true;
      else start.current={x:e.clientX,y:e.clientY,pointer:e.pointerId,moved:false};
    },
    onPointerMoveCapture(e: PointerEvent) {
      const p=start.current;
      if (p && p.pointer===e.pointerId && Math.hypot(e.clientX-p.x,e.clientY-p.y)>4) p.moved=true;
    },
    onClickCapture(e: MouseEvent) {
      if (e.detail && start.current?.moved) { e.stopPropagation(); e.preventDefault(); }
      start.current=null;
    },
    onPointerCancelCapture() { start.current=null; },
    onContextMenu(e: MouseEvent) { e.preventDefault(); },
  };
}
