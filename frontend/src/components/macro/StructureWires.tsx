import { useLayoutEffect, useMemo, useRef } from 'react';
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber';
import { Color, InstancedMesh, LineCurve3, Object3D, Vector3, type Curve } from 'three';
import { cueFraction, directionCues, outerRail, relationTo, wireCurve, wireStyle, type DirectionCue, type Wire } from './focusPaths';
import type { Cassette } from './structureSpace';

interface Segment { a: Vector3; b: Vector3; wireIndex: number }
const segmentUp = new Vector3(0, 1, 0);
const ignorePick = () => {};

/** Static arrows remain readable after this short direction cue has finished. */
function DirectionMarkers({curves, cues, dark}: {curves: Curve<Vector3>[]; cues: DirectionCue[]; dark: boolean}) {
  const mesh = useRef<InstancedMesh>(null);
  const start = useRef<number | null>(null);
  const marker = useMemo(() => new Object3D(), []);
  const twoPasses = cues.some(c => c.direction === 'incoming') && cues.some(c => c.direction === 'outgoing');
  const invalidate = useThree(s => s.invalidate);
  useLayoutEffect(() => {
    start.current = performance.now();
    if (mesh.current) mesh.current.count = 0;
    invalidate();
  }, [cues, invalidate]);
  useFrame(() => {
    if (start.current === null || !mesh.current) return;
    const progress = (performance.now() - start.current) / (twoPasses ? 1120 : 640);
    let count = 0;
    for (const cue of cues) {
      const t = cueFraction(progress, cue.direction, twoPasses);
      if (t === null) continue;
      curves[cue.index].getPoint(t, marker.position);
      marker.updateMatrix();
      mesh.current.setMatrixAt(count++, marker.matrix);
    }
    mesh.current.count = count;
    mesh.current.instanceMatrix.needsUpdate = true;
    if (progress < 1) invalidate();
    else start.current = null;
  });
  return <instancedMesh ref={mesh} args={[undefined, undefined, cues.length]} raycast={ignorePick} frustumCulled={false}>
    <sphereGeometry args={[.069, 10, 7]}/>
    <meshBasicMaterial color={dark ? '#fff5cc' : '#38284c'} toneMapped={false}/>
  </instancedMesh>;
}

interface Props {
  wires: Wire[];
  onPick: (id: string) => void;
  selectedId?: string | null;
  dark?: boolean;
  reducedMotion?: boolean;
}

/** All links share two draw calls. Selection recolors the existing topology. */
export function StructureWires({wires, onPick, selectedId = null, dark = false, reducedMotion = false}: Props) {
  const tubes = useRef<InstancedMesh>(null);
  const tips = useRef<InstancedMesh>(null);
  const invalidate = useThree(s => s.invalidate);
  const geometry = useMemo(() => {
    const pipes: Segment[] = [], arrows: Segment[] = [];
    const curves = wires.map(wireCurve);
    curves.forEach((curve, wireIndex) => {
      const wire = wires[wireIndex];
      const residual = wire.kind === 'residual';
      const points = curve.getPoints(curve instanceof LineCurve3 && !wire.muted ? 1 : 18);
      for (let i = 1; i < points.length; i++) {
        if ((wire.muted || residual) && i > 2 && i < points.length - 3 && i % 3 === 0) continue;
        pipes.push({a: points[i - 1], b: points[i], wireIndex});
      }
      const t = residual ? .54 : .58;
      const middle = curve.getPoint(t), tangent = curve.getTangent(t);
      arrows.push({a: middle.clone().addScaledVector(tangent, -.117), b: middle.clone().addScaledVector(tangent, .117), wireIndex});
      if (residual || outerRail(wire)) {
        const landing = curve.getPoint(1), incoming = curve.getTangent(1);
        arrows.push({a: landing.clone().addScaledVector(incoming, -.43),
          b: landing.clone().addScaledVector(incoming, -.19), wireIndex});
      }
    });
    return {pipes, arrows, curves};
  }, [wires]);
  const cues = useMemo(() => directionCues(wires, selectedId, reducedMotion), [wires, selectedId, reducedMotion]);
  useLayoutEffect(() => {
    const object = new Object3D(), direction = new Vector3(), color = new Color();
    const styles = wires.map(w => wireStyle(w.kind, relationTo(w, selectedId), dark));
    for (const [mesh, segments, arrow] of [
      [tubes.current, geometry.pipes, false], [tips.current, geometry.arrows, true],
    ] as const) {
      if (!mesh) continue;
      segments.forEach(({a, b, wireIndex}, i) => {
        const style = styles[wireIndex];
        const radius = arrow ? style.radius * 2.32 + .025 : style.radius;
        direction.subVectors(b, a);
        object.position.addVectors(a, b).multiplyScalar(.5);
        // A slight overlap closes the outside edge of each curved elbow.
        const length = direction.length() + (arrow ? 0 : radius*.38);
        object.scale.set(radius, length, radius);
        object.quaternion.setFromUnitVectors(segmentUp, direction.normalize());
        object.updateMatrix();
        mesh.setMatrixAt(i, object.matrix);
        mesh.setColorAt(i, color.set(style.color));
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.computeBoundingSphere();
    }
    invalidate();
  }, [geometry, wires, selectedId, dark, invalidate]);
  if (!geometry.pipes.length) return null;
  function pick(event: ThreeEvent<MouseEvent>, segments: Segment[]) {
    if (event.delta > 4 || event.instanceId === undefined) return;
    event.stopPropagation();
    onPick(wires[segments[event.instanceId].wireIndex].targetId);
  }
  return <>
    <instancedMesh ref={tubes} args={[undefined, undefined, geometry.pipes.length]} onClick={e => pick(e, geometry.pipes)}>
      <cylinderGeometry args={[1,1,1,10,1,true]}/><meshStandardMaterial metalness={.07} roughness={.53}/>
    </instancedMesh>
    <instancedMesh ref={tips} args={[undefined, undefined, geometry.arrows.length]} onClick={e => pick(e, geometry.arrows)}>
      <coneGeometry args={[1,1,12]}/><meshStandardMaterial metalness={.08} roughness={.47}/>
    </instancedMesh>
    {cues.length > 0 && <DirectionMarkers curves={geometry.curves} cues={cues} dark={dark}/>}
  </>;
}

export function layerWires(item: Cassette, traced: boolean): Wire[] {
  const placed = new Map(item.parts.map(p => [p.part.id, p]));
  return item.stage.edges.flatMap(edge => {
    const left = placed.get(edge.from), right = placed.get(edge.to);
    if (!left || !right) return [];
    const experts = [left.part, right.part].filter(p => p.kind === 'expert');
    const muted = traced && experts.some(p => p.opIds.length === 0);
    return [{from: left.at, to: right.at, sourceId: edge.from, targetId: edge.to, kind: edge.kind, muted,
      unconfirmedExpert: !traced && experts.length > 0}];
  });
}
