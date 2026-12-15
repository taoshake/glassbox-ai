import { CubicBezierCurve3, CurvePath, LineCurve3, Vector3, type Curve } from 'three';
import type { Point3 } from './cityLayout';
import type { StructureEdge } from './structureTypes';

export interface Wire {
  from: Point3;
  to: Point3;
  sourceId: string;
  targetId: string;
  kind: StructureEdge['kind'];
  muted?: boolean;
  unconfirmedExpert?: boolean;
}

type Relation = 'idle' | 'normal' | 'incoming' | 'outgoing' | 'context';
type Direction = 'incoming' | 'outgoing';

export function relationTo(wire: Wire, selectedId: string | null): Relation {
  if (wire.muted) return 'idle';
  if (!selectedId) return 'normal';
  if (wire.targetId === selectedId) return 'incoming';
  if (wire.sourceId === selectedId) return 'outgoing';
  return 'context';
}

// A training record may include an auxiliary loss for each MoE layer and a
// parameter write shared by embedding and projection. Their direct edges
// leave the cassette bank so they cannot be mistaken for the sequential path.
export function outerRail(wire: Wire): -1 | 0 | 1 {
  if (wire.kind === 'update' && wire.sourceId === 'training:optimizer') return 1;
  if (wire.kind === 'route' && wire.targetId === 'training:loss') return -1;
  if (wire.kind === 'gradient' && wire.sourceId === 'training:loss' && wire.targetId.startsWith('layer:')) return -1;
  return 0;
}

export function wireCurve(wire: Wire): Curve<Vector3> {
  const a = new Vector3(...wire.from), b = new Vector3(...wire.to);
  const span = b.x - a.x;
  const rail = outerRail(wire);
  if (rail) {
    const offset = Math.sign(span) * Math.min(1.0, Math.abs(span) / 5);
    const depth = 2.65 + .7 * Math.abs(span) / (Math.abs(span) + 9);
    const z = (rail > 0 ? Math.max(a.z, b.z) : Math.min(a.z, b.z)) + rail * depth;
    const y = Math.max(a.y, b.y) + .38;
    const start = new Vector3(a.x + offset, y, z), end = new Vector3(b.x - offset, y, z);
    const path = new CurvePath<Vector3>();
    path.add(new CubicBezierCurve3(a, new Vector3(a.x, y, z - rail * .55),
      new Vector3(start.x - offset * .65, y, z), start));
    path.add(new LineCurve3(start, end));
    path.add(new CubicBezierCurve3(end, new Vector3(end.x + offset * .65, y, z),
      new Vector3(b.x, y, z - rail * .55), b));
    return path;
  }
  if (wire.kind !== 'residual' && a.y === b.y && (a.z === b.z || a.x === b.x)) return new LineCurve3(a, b);
  const lift = wire.kind === 'residual' ? .97 : 0;
  const side = wire.kind === 'residual' ? -1.15 : 0;
  return new CubicBezierCurve3(a, new Vector3(a.x + span * .42, a.y + lift, a.z + side),
    new Vector3(b.x - span * .42, b.y + lift, b.z + side), b);
}

export function wireStyle(kind: Wire['kind'], relation: Relation, dark: boolean) {
  const focused = relation === 'incoming' || relation === 'outgoing';
  const base = dark ? {
    flow: '#91c0eb', route: '#f9b877', residual: '#ff9947', gradient: '#ce91fc', update: '#57d4ca',
  } : {
    flow: '#516e98', route: '#b5641a', residual: '#d1611c', gradient: '#893eb9', update: '#117784',
  };
  const emphasis = dark ? {
    flow: '#73e2ff', route: '#ffd9a4', residual: '#ffd088', gradient: '#f5c8ff', update: '#b1fff2',
  } : {
    flow: '#1566d2', route: '#ab4e10', residual: '#cf500c', gradient: '#9b39b5', update: '#067878',
  };
  if (relation === 'idle') return {color: dark ? '#687182' : '#b5b5be', radius: .013};
  if (relation === 'context') return {color: dark ? '#536a88' : '#98aeca', radius: .012};
  if (!focused) return {color: base[kind], radius: kind === 'residual' ? .031 : .021};
  return {
    color: relation === 'outgoing' && kind === 'flow' ? (dark ? '#c39fff' : '#7444d3') : emphasis[kind],
    radius: .036,
  };
}

export interface DirectionCue { index: number; direction: Direction }

export function directionCues(wires: Wire[], selectedId: string | null, reducedMotion: boolean): DirectionCue[] {
  if (!selectedId || reducedMotion) return [];
  const cues: DirectionCue[] = [];
  wires.forEach((wire, index) => {
    if (wire.unconfirmedExpert) return;
    const direction = relationTo(wire, selectedId);
    if (direction === 'incoming' || direction === 'outgoing') cues.push({index, direction});
  });
  // Keep wide fan-outs entirely static; animating a sample would imply that
  // an unmarked head or expert did not participate.
  return cues.length <= 8 ? cues : [];
}

// One visual reading cue per pick. These fractions describe screen motion,
// independent of trace timings, tensor values, batch size, or route weights.
export function cueFraction(progress: number, direction: Direction, twoPasses: boolean): number | null {
  const fraction = twoPasses ? progress * 2 - (direction === 'outgoing' ? 1 : 0) : progress;
  if (fraction < 0 || fraction >= 1) return null;
  return .06 + .88 * fraction;
}
