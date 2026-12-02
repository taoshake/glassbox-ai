import { useLayoutEffect, useMemo, useRef } from 'react';
import { useThree, type ThreeEvent } from '@react-three/fiber';
import { Color, CubicBezierCurve3, InstancedMesh, Object3D, Vector3 } from 'three';
import type { Point3 } from './cityLayout';
import type { StructureEdge } from './structureTypes';
import type { Cassette } from './structureSpace';

interface Segment { a: Vector3; b: Vector3; radius: number; color: string; targetId: string }
interface Wire { from: Point3; to: Point3; targetId: string; kind: StructureEdge['kind']; muted?: boolean; active?: boolean }
const segmentUp = new Vector3(0,1,0);

/** All data links live in one pair of instanced meshes, even for many heads. */
export function StructureWires({wires, onPick}: {wires: Wire[]; onPick: (id: string) => void}) {
  const tubes = useRef<InstancedMesh>(null);
  const tips = useRef<InstancedMesh>(null);
  const invalidate = useThree(s=>s.invalidate);
  const geometry = useMemo(() => {
    const pipes: Segment[] = [], arrows: Segment[] = [];
    for (const wire of wires) {
      const a = new Vector3(...wire.from), b = new Vector3(...wire.to);
      const skip = wire.kind === 'residual';
      const updating = wire.kind === 'update';
      const color = wire.muted ? '#c4c1ce' : skip ? '#b35e28' : updating ? '#247689' :
        wire.kind === 'gradient' ? '#8e4fbb' : wire.active ? '#5542b0' : wire.kind === 'route' ? '#ab6c32' : '#78769e';
      const lift = updating ? 1.28 : skip ? .97 : 0;
      const side = updating ? 2.5 : skip ? -1.15 : 0;
      const span = b.x-a.x;
      const curve = new CubicBezierCurve3(a,new Vector3(a.x+span*.42,a.y+lift,a.z+side),
        new Vector3(b.x-span*.42,b.y+lift,b.z+side),b);
      const samples = curve.getPoints(18);
      for(let i=1;i<samples.length;i++) {
        if((wire.muted || skip) && i > 2 && i < samples.length-3 && i % 3 === 0) continue;
        pipes.push({a:samples[i-1], b:samples[i],radius:wire.active ? .042 : skip ? .033 : .022,color,targetId:wire.targetId});
      }
      const t = skip ? .54 : .64;
      const middle = curve.getPoint(t), tangent = curve.getTangent(t);
      arrows.push({a:middle.clone().addScaledVector(tangent,-.105), b:middle.clone().addScaledVector(tangent,.105),radius:skip ? .092 : .077,color,targetId:wire.targetId});
      if (skip) {
        const incoming = curve.getTangent(1);
        // The residual junction has a finite housing. Put the tip against its
        // outer face and keep the last section continuous into the plus sign.
        arrows.push({a:b.clone().addScaledVector(incoming,-.42), b:b.clone().addScaledVector(incoming,-.19),
          radius:.09,color,targetId:wire.targetId});
      }
    }
    return {pipes, arrows};
  }, [wires]);
  useLayoutEffect(()=>{
    const obj = new Object3D(), direction = new Vector3(), color = new Color();
    for(const [mesh, segments] of [[tubes.current, geometry.pipes], [tips.current, geometry.arrows]] as const) {
      if(!mesh) continue;
      segments.forEach(({a,b,radius,color:tint},i)=>{
        direction.subVectors(b,a);
        obj.position.addVectors(a,b).multiplyScalar(.5);
        obj.scale.set(radius, direction.length(), radius);
        obj.quaternion.setFromUnitVectors(segmentUp,direction.normalize());
        obj.updateMatrix();
        mesh.setMatrixAt(i,obj.matrix);
        mesh.setColorAt(i,color.set(tint));
      });
      mesh.instanceMatrix.needsUpdate=true;
      if(mesh.instanceColor) mesh.instanceColor.needsUpdate=true;
      mesh.computeBoundingSphere();
    }
    invalidate();
  },[geometry,invalidate]);
  if(!geometry.pipes.length) return null;
  function pick(event: ThreeEvent<MouseEvent>, segments: Segment[]) {
    if (event.delta > 4 || event.instanceId === undefined) return;
    event.stopPropagation();
    onPick(segments[event.instanceId].targetId);
  }
  return <>
    <instancedMesh ref={tubes} args={[undefined,undefined,geometry.pipes.length]} onClick={event=>pick(event,geometry.pipes)}>
      <cylinderGeometry args={[1,1,1,5]}/><meshBasicMaterial toneMapped={false}/>
    </instancedMesh>
    <instancedMesh ref={tips} args={[undefined,undefined,geometry.arrows.length]} onClick={event=>pick(event,geometry.arrows)}>
      <coneGeometry args={[1,1,6]}/><meshBasicMaterial toneMapped={false}/>
    </instancedMesh>
  </>;
}

export function layerWires(item: Cassette, selectedId: string | null, traced: boolean): Wire[] {
  const placed = new Map(item.parts.map(p => [p.part.id, p]));
  return item.stage.edges.flatMap(edge=>{
    const left=placed.get(edge.from),right=placed.get(edge.to);
    if(!left || !right) return [];
    const inactiveExpert = traced && [left.part,right.part].some(p=>p.kind==='expert' && p.opIds.length===0);
    return [{from:left.at, to:right.at,targetId:edge.to,kind:edge.kind,muted:inactiveExpert,active:edge.from===selectedId||edge.to===selectedId}];
  });
}
