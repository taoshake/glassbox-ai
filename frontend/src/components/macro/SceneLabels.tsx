import { useLayoutEffect, useMemo, type RefObject } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { Vector3 } from 'three';
import type { Point3 } from './cityLayout';
import { placeLabels } from './labelPlacement';
import styles from './TensorCity.module.css';

export interface SceneLabel {
  id: string;
  text: string;
  position: Point3;
  active?: boolean;
  lift?: number;
}

interface Props {
  labels: SceneLabel[];
  overlay: RefObject<HTMLDivElement | null>;
}

// The outer DOM tree owns every label and leader. The canvas only positions them.
export function SceneLabelOverlay({labels, overlay}: Props) {
  return <div ref={overlay} className={styles.labels} aria-hidden="true">
    <svg>{labels.map(label => <line key={label.id} />)}</svg>
    {labels.map(label => <span key={label.id} className={label.active ? styles.moduleLabel : styles.deckLabel}>
      {label.text}
    </span>)}
  </div>;
}

export function LabelProjector({labels, overlay}: Props) {
  const point = useMemo(() => new Vector3(), []);
  const invalidate = useThree(state => state.invalidate);
  useLayoutEffect(() => invalidate(), [labels, invalidate]);
  useFrame(({camera, size}) => {
    const root = overlay.current;
    if (!root || root.children.length !== labels.length + 1) return;
    camera.updateMatrixWorld();
    const anchors = labels.map((label, index) => {
      point.set(...label.position).project(camera);
      if (Math.abs(point.x) > 1 || Math.abs(point.y) > 1 || Math.abs(point.z) > 1) return null;
      const element = root.children[index + 1] as HTMLElement;
      return {x: (point.x + 1) * size.width / 2, y: (1 - point.y) * size.height / 2,
        width: element.offsetWidth, height: element.offsetHeight, lift: label.lift};
    });
    const boxes = placeLabels(anchors, size.width, size.height);
    boxes.forEach((box, index) => {
      const element = root.children[index + 1] as HTMLElement;
      const line = root.children[0].children[index] as SVGLineElement;
      const anchor = anchors[index];
      element.style.visibility = line.style.visibility = box ? 'visible' : 'hidden';
      if (!box || !anchor) return;
      element.style.transform = `translate(${Math.round(box.x)}px,${Math.round(box.y)}px)`;
      line.setAttribute('x1', String(anchor.x));
      line.setAttribute('y1', String(anchor.y));
      line.setAttribute('x2', String(Math.max(box.x, Math.min(box.x + box.width, anchor.x))));
      line.setAttribute('y2', String(Math.max(box.y, Math.min(box.y + box.height, anchor.y))));
    });
  });
  return null;
}
