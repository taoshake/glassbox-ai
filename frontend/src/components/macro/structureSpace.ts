import type { Point3 } from './cityLayout';
import type { ModelStructure, StructurePart, StructureStage } from './structureTypes';

export interface PlacedPart {
  part: StructurePart;
  at: Point3;
  size: number;
}
export interface Cassette {
  stage: StructureStage;
  x: number;
  width: number;
  depth: number;
  open: boolean;
  parts: PlacedPart[];
}
export interface StructureSpace {
  cases: Cassette[];
  width: number;
  depth: number;
  focus: Cassette | undefined;
}

// Local x follows the residual stream. Parallel projections, heads and experts
// use z lanes. These dimensions are schematic and independent of the weights.
function bank(parts: StructurePart[], item: StructurePart, x: number): PlacedPart {
  const slot = parts.indexOf(item);
  const columns = Math.ceil(parts.length / 7);
  const lanes = Math.ceil(parts.length / columns);
  const col = Math.floor(slot / lanes);
  const row = slot % lanes;
  const xGap = Math.min(.9, 1.5 / columns);
  const zGap = Math.min(1.02, 3.8 / lanes);
  return {part: item, at: [x + (col - (columns - 1) / 2) * xGap, .68, (row - (lanes - 1) / 2) * zGap],
    size: Math.min(.76, zGap * .87, columns > 1 ? xGap * .85 : .76)};
}

function placeParts(stage: StructureStage): PlacedPart[] {
  if (stage.kind === 'loss' || stage.kind === 'optimizer') {
    const positions: Record<string, [number, number]> = {
      scores: [-3.8,-1], targets: [-3.8,1], nll: [0,0], aux: [0,1.5], total: [3.6,0],
      seed: [2.8,0], logitsGrad: [-2.8,0], gradient: [-3.8,0], first: [-.8,-1], second: [-.8,1],
      old: [.9,1.9], apply: [3.8,0],
    };
    return stage.parts.map(part => {
      const [x,z] = positions[part.id.split('/').at(-1)!] ?? [0,0];
      return {part,at:[x,.68,z],size:1};
    });
  }
  const heads = stage.parts.filter(p => p.kind === 'head');
  const experts = stage.parts.filter(p => p.kind === 'expert');
  const residuals = stage.parts.filter(p => p.kind === 'residual');
  const other = stage.parts.filter(p => p.kind === 'other' && !p.id.endsWith('/input') && !p.id.endsWith('/position'));
  return stage.parts.map(part => {
    if (part.kind === 'head') return bank(heads, part, -2.08);
    if (part.kind === 'expert') return bank(experts, part, 3.23);
    let x: number, z = 0;
    switch (part.kind) {
      case 'inputNorm': x = -4.80; break;
      case 'query': x = -3.66; z = -1.15; break;
      case 'key': x = -3.66; break;
      case 'value': x = -3.66; z = 1.15; break;
      case 'attentionOutput': x = -.77; break;
      case 'residual': x = part === residuals[0] ? .13 : 5.56; break;
      case 'postNorm': x = 1.12; break;
      case 'gate': x = 2.27; z = -.85; break;
      case 'up': x = 2.27; z = .85; break;
      case 'mix': x = 3.50; break;
      case 'down': x = 4.57; break;
      case 'router': x = 2.17; break;
      case 'combine': x = 4.59; break;
      default:
        if (part.id.endsWith('/position')) {x=-4.65; z=-1.75;}
        else if (part.id.endsWith('/input')) x=-5.65;
        else {
          const placed = bank(other,part,-5.68);
          placed.at[2] = 1.45 + .4 * placed.at[2];
          placed.size *= .45;
          return placed;
        }
    }
    return {part, at: [x, .68, z], size: part.kind === 'residual' || part.kind === 'other' ? .54 : .74};
  });
}

export function buildStructureSpace(structure: ModelStructure, expandedStageId: string | null): StructureSpace {
  const count = structure.stages.filter(stage => stage.kind === 'layer').length;
  const expanded = structure.stages.some(stage => stage.id === expandedStageId && stage.parts.length > 0);
  const cassetteWidth = expanded ? 1.5 : Math.max(.55, Math.min(3.1, 15 / Math.max(1,count)));
  const gap = count > 12 ? .3 : .56;
  let cursor = 0;
  const cases = structure.stages.map(stage => {
    const open = expanded && stage.id === expandedStageId;
    const width = open ? 12.7 : stage.kind === 'layer' ? cassetteWidth :
      stage.kind === 'embedding' ? 1.9 : stage.kind === 'vocabulary' ? 1.52 : 1.08;
    const item = {stage, x: cursor + width / 2, width,
      depth: open ? 5.1 : stage.kind === 'layer' ? 3.25 : 2.7,
      open, parts: open ? placeParts(stage) : []};
    cursor += width + gap;
    return item;
  });
  const width = Math.max(1, cursor - gap);
  for (const item of cases) item.x -= width / 2;
  return {cases, width, depth: expanded ? 5.65 : 3.9, focus: cases.find(c => c.open)};
}

export function cameraFrame(space: StructureSpace, viewport: { width:number; height:number }, part?: PlacedPart, overhead=false) {
  const focus = space.focus;
  const narrow = viewport.width < 590;
  const head = part?.part.kind === 'head';
  const width = head ? 3.95 : part ? Math.max(.95,part.size*3.6) : focus ? focus.width + (narrow ? .15 : 1.2) : space.width + .5;
  const depth = head ? 3.55 : part ? Math.max(.90,part.size*2.7) : space.depth + .25;
  const height = part ? Math.max(.55,part.size*1.45) : 2.15;
  // Projecting the bounding box onto the view axes keeps even a long multi-layer
  // stack in frame. The selected layer is framed with some adjoining context.
  // Flatter angles let a long model use the width of a short laptop screen.
  const wide = Math.max(0, Math.min(1,(viewport.width / Math.max(viewport.height,1) - 2) / 1.05));
  const dx = overhead ? 0 : head ? .17 : narrow ? .96 : (focus ? .32 : .52) * (1 - .65 * wide);
  const dy = overhead ? 12 : narrow ? 1.26 : (focus ? .95 : 1.03) - wide * .22;
  const dz = 1.32;
  const horizontal = Math.hypot(dx, dz), distance = Math.hypot(horizontal, dy);
  const spanX = (dz * width + dx * depth) / horizontal;
  const spanY = height * horizontal / distance + (dx * width + dz * depth) / horizontal * dy / distance;
  const zoom = Math.max(.05, Math.min((viewport.width - 20) / spanX, (viewport.height - (part ? 45 : 28)) / spanY));
  // The first and last heads share the same input lanes. Keep Q, K and V
  // in the close-up when switching heads, including in the overhead view.
  const center: Point3 = part && focus ? [focus.x+part.at[0], .72, head ? 0 : part.at[2]] : [focus?.x ?? 0, .68, 0];
  return {zoom, center, direction: [dx,dy,dz] as Point3};
}
