import { useMemo, type RefObject } from 'react';
import { useFrame } from '@react-three/fiber';
import { Vector3 } from 'three';
import type { WorldPoint } from './replayGeometry';
import styles from './ReplayCanvas.module.css';

export interface GroundTick {
  id: string; text: string; position: WorldPoint;
  axis: 'row' | 'column'; active: boolean; end: boolean;
}
export function GroundLabels({ticks, overlay}: {ticks: GroundTick[]; overlay: RefObject<SVGSVGElement | null>}) {
  return <svg ref={overlay} className={styles.axes} aria-hidden="true">{ticks.map(tick =>
    <g key={tick.id} data-active={tick.active || undefined}><line/><text>{tick.text}</text></g>)}</svg>;
}

interface Box {x: number; y: number; w: number; h: number}
export function TickProjector({ticks, overlay, center}: {
  ticks: GroundTick[]; overlay: RefObject<SVGSVGElement | null>; center: WorldPoint;
}) {
  const v = useMemo(() => new Vector3(), []);
  const priority = useMemo(() => ticks.map((tick,i) => ({i, weight: tick.active ? 2 : tick.end ? 1 : 0}))
    .sort((a,b) => b.weight-a.weight), [ticks]);
  useFrame(({camera,size}) => {
    const root = overlay.current;
    if (!root || root.children.length !== ticks.length) return;
    camera.updateMatrixWorld();
    v.set(...center).project(camera);
    const cx = (v.x+1)*size.width/2, cy = (1-v.y)*size.height/2;
    const used: Box[] = [];
    for (const {i} of priority) {
      const tick = ticks[i], el = root.children[i] as SVGGElement;
      const line = el.children[0], text = el.children[1] as SVGTextElement;
      v.set(...tick.position).project(camera);
      const x = (v.x+1)*size.width/2, y = (1-v.y)*size.height/2;
      const row = tick.axis === 'row', left = row && x <= cx;
      const tx = row ? x+(left ? -5 : 5) : x, ty = row ? y : y+(y >= cy ? 8 : -8);
      const w = text.getComputedTextLength()+3, h = 14;
      const box = {x: tx - (row ? (left ? w : 0) : w/2), y: ty-h/2, w, h};
      // Never move a token label to a different row. Keep active/end ticks
      // first and thin out neighbours when a projection gets crowded.
      const fits = Math.abs(v.z) <= 1 && box.x >= 0 && box.y >= 0 &&
        box.x+w <= size.width && box.y+h <= size.height &&
        !used.some(other => box.x < other.x+other.w+2 && box.x+w+2 > other.x &&
          box.y < other.y+other.h+1 && box.y+h+1 > other.y);
      el.style.visibility = fits ? 'visible' : 'hidden';
      if (!fits) continue;
      used.push(box);
      line.setAttribute('x1',String(x)); line.setAttribute('y1',String(y));
      line.setAttribute('x2',String(tx)); line.setAttribute('y2',String(ty));
      text.setAttribute('x',String(tx)); text.setAttribute('y',String(ty));
      text.setAttribute('text-anchor',row ? (left ? 'end' : 'start') : 'middle');
    }
  });
  return null;
}
