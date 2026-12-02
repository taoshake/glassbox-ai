import type { ElkNode } from 'elkjs/lib/elk-api';

interface Connection { source: string; target: string }
interface Point { x: number; y: number }
export interface LessonLayout {
  width: number;
  height: number;
  positions: Map<string, Point>;
  paths: string[];
}

const padding = 24;
const gap = 34;
let engine: Promise<InstanceType<typeof import('elkjs/lib/elk.bundled.js').default>> | undefined;

/** Fast, deterministic layouts for the common chain and collection views.
 * Graphs with real branches use the same layered routing engine as the graph workbench. */
export async function arrangeLesson(
  ids: string[], edges: Connection[], width: number, height: number, vertical: boolean, availableWidth: number,
): Promise<LessonLayout> {
  const positions = new Map<string, Point>();
  const linear = edges.length === ids.length - 1 &&
    ids.slice(1).every((id, i) => edges.some(edge => edge.source === ids[i] && edge.target === id));
  if (!edges.length || linear) {
    const columns = linear ? (vertical ? 1 : ids.length) :
      Math.max(1, Math.min(ids.length, Math.floor((availableWidth - padding * 2 + gap) / (width + gap))));
    ids.forEach((id, i) => positions.set(id, {
      x: padding + (i % columns) * (width + gap),
      y: padding + Math.floor(i / columns) * (height + gap),
    }));
    const paths = edges.map(edge => {
      const a = positions.get(edge.source)!, b = positions.get(edge.target)!;
      return vertical
        ? `M ${a.x + width / 2} ${a.y + height} V ${b.y - 3}`
        : `M ${a.x + width} ${a.y + height / 2} H ${b.x - 3}`;
    });
    return {
      width: columns * (width + gap) - gap + 2 * padding,
      height: Math.ceil(ids.length / columns) * (height + gap) - gap + 2 * padding,
      positions, paths,
    };
  }

  engine ??= import('elkjs/lib/elk.bundled.js').then(({ default: ELK }) => new ELK()).catch(error => {
    engine = undefined;
    throw error;
  });
  const spec: ElkNode = {
    id: 'diagram',
    layoutOptions: {
      'elk.algorithm': 'layered', 'elk.direction': vertical ? 'DOWN' : 'RIGHT',
      'elk.edgeRouting': 'ORTHOGONAL', 'elk.spacing.nodeNode': '26',
      'elk.layered.spacing.nodeNodeBetweenLayers': String(gap),
      'elk.padding': `[top=${padding},left=${padding},bottom=${padding},right=${padding}]`,
      'elk.layered.considerModelOrder.strategy': 'NODES_AND_EDGES',
    },
    children: ids.map((id, index) => ({
      id, width, height, layoutOptions: { 'elk.portConstraints': 'FIXED_POS' },
      ports: [
        { id: `port-in/${index}`, x: vertical ? width / 2 : 0, y: vertical ? 0 : height / 2,
          width: 0, height: 0, layoutOptions: { 'elk.port.side': vertical ? 'NORTH' : 'WEST' } },
        { id: `port-out/${index}`, x: vertical ? width / 2 : width, y: vertical ? height : height / 2,
          width: 0, height: 0, layoutOptions: { 'elk.port.side': vertical ? 'SOUTH' : 'EAST' } },
      ],
    })),
    edges: edges.map((edge, i) => ({ id: `edge/${i}`,
      sources: [`port-out/${ids.indexOf(edge.source)}`], targets: [`port-in/${ids.indexOf(edge.target)}`],
    })),
  };
  const layout = await (await engine).layout(spec);
  for (const node of layout.children ?? []) positions.set(node.id, { x: node.x!, y: node.y! });
  const routes = new Map((layout.edges ?? []).map(edge => [edge.id, edge.sections?.map(section =>
    [section.startPoint, ...(section.bendPoints ?? []), section.endPoint]
      .map((p, i) => `${i ? 'L' : 'M'} ${p.x} ${p.y}`).join(' '),
  ).join(' ')]));
  return { width: layout.width!, height: layout.height!, positions,
    paths: edges.map((_, i) => routes.get(`edge/${i}`) ?? '') };
}
