import type { OpRecord, TraceSummary } from '../../types/api';

export type Point3 = [number, number, number];
type Kind = 'embedding' | 'norm' | 'projection' | 'attention' | 'feedforward' | 'expert' |
  'router' | 'residual' | 'lmHead' | 'sampling' | 'operator';
export interface CityBlock {
  kind: Kind;
  label: string;
  op: OpRecord;
  opIds: string[];
  tensorId: string | null;
  position: Point3;
  size: Point3;
}
interface CityDeck { layer: number | null; label: string; z: number; width: number; depth: number }
type Trace = Pick<TraceSummary, 'ops' | 'tensors'>;
type Site = [kind: Kind, x: number, z: number, size: Point3];

// Each recorded operation maps to one building, including non-projecting steps inside an expert.
function moduleKey(op: OpRecord) {
  if (op.layer_idx === null) return op.block;
  if (op.block === 'self_attn') {
    const projection = /^attn\.([qkvo])_proj$/.exec(op.op_type);
    return projection ? projection[1] : 'attention';
  }
  if (op.block === 'mlp' || op.block === 'mlp_moe') {
    const part = op.op_type.split('.').at(-1);
    if (op.op_type.startsWith('moe.') && !op.op_type.startsWith('moe.expert.')) return 'router';
    const branch = part === 'up_proj' ? 'up' : part === 'down_proj' ? 'down' : 'gate';
    return op.op_type.startsWith('moe.expert.') ? `expert:${op.attributes.expert_idx}:${branch}` : branch;
  }
  return op.block;
}

const sites: Record<string, Site> = {
  embedding: ['embedding', 0, 0, [4.7, 1.65, 1.9]],
  final_norm: ['norm', 0, 0, [1.3, 2.35, 1.3]],
  lm_head: ['lmHead', 0, 0, [4.8, 3.7, 1.05]],
  sampling: ['sampling', 0, 0, [2.7, 1.1, 1.1]],
  input_layernorm: ['norm', -2.05, -2.1, [0.95, 2, 0.95]],
  post_attention_layernorm: ['norm', 1.6, -2.1, [0.95, 2, 0.95]],
  q: ['projection', -4.9, -1.95, [3, 1.7, 0.32]],
  k: ['projection', -4.9, -0.65, [3, 1.7, 0.32]],
  v: ['projection', -4.9, 0.65, [3, 1.7, 0.32]],
  attention: ['attention', -2.1, 0.4, [1.85, 1.85, 1.85]],
  o: ['projection', -4.0, 2.1, [3, 1.7, 0.32]],
  residual_1: ['residual', 0, -1.9, [0.64, 0.38, 0.65]],
  residual_2: ['residual', 0, 2.1, [0.64, 0.38, 0.65]],
  gate: ['feedforward', 4.6, -1.75, [3.7, 2.2, 0.35]],
  up: ['feedforward', 4.6, 0, [3.7, 2.2, 0.35]],
  down: ['feedforward', 4.6, 1.75, [3.7, 2.2, 0.35]],
  router: ['router', 1.55, 0.2, [1.1, 1.55, 1.3]],
};

function siteFor(key: string, experts: string[], fallback: number): Site {
  if (sites[key]) return sites[key];
  if (key.startsWith('expert:')) {
    const [, index, branch] = key.split(':');
    const place = experts.indexOf(index);
    return ['expert', 3.35 + (place % 2) * 2, -1.75 + Math.floor(place / 2) * 5 +
      ['gate', 'up', 'down'].indexOf(branch) * 1.28, [1.55, 1.6, 0.28]];
  }
  return ['operator', -5, 4 + fallback * 1.5, [1.8, 1.1, 0.8]];
}

const stageNames: Record<string, string> = {
  embedding: '词嵌入', final_norm: '最终归一化', lm_head: '词表投影', sampling: '采样',
};

export function buildCityLayout(trace: Trace) {
  const stages = new Map<string, Map<string, OpRecord[]>>();
  for (const op of [...trace.ops].sort((left, right) => left.op_index - right.op_index)) {
    const stage = op.layer_idx === null ? op.block : `layer:${op.layer_idx}`;
    if (!stages.has(stage)) stages.set(stage, new Map());
    const groups = stages.get(stage)!;
    const key = moduleKey(op);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(op);
  }

  const blocks: CityBlock[] = [], decks: CityDeck[] = [];
  let cursor = 0;
  for (const [stage, groups] of stages) {
    const keys = [...groups.keys()];
    const experts = [...new Set(keys.filter(k => k.startsWith('expert:')).map(k => k.split(':')[1]))];
    const layer = groups.values().next().value![0].layer_idx;
    const width = layer === null ? 7 : 14.3;
    const base = cursor + (layer === null ? 1.65 : 3.4);
    let back = base + (layer === null ? 1.65 : 3.4);
    let fallback = 0;
    for (const [key, members] of groups) {
      const [kind, x, z, footprint] = siteFor(key, experts, fallback);
      if (kind === 'operator') fallback++;
      const representative = members.find(op =>
        op.op_type === 'attn.softmax_prob' || op.op_type === 'rmsnorm.scale' ||
        op.op_type.endsWith('gate_proj') || op.op_type === 'moe.router_logits')
        ?? members.find(op => op.op_type === 'attn.qk_matmul') ?? members.at(-1)!;
      const useWeight = ['projection', 'feedforward', 'expert', 'lmHead', 'router'].includes(kind);
      const slot = (useWeight ? representative.params.find(p => p.slot === 'weight') : undefined)
        ?? representative.outputs[0];
      const tensorId = slot?.tensor_id ?? null;
      const shape = tensorId ? trace.tensors[tensorId]?.shape : undefined;
      const size: Point3 = [...footprint];
      // Architecture dimensions use a compressed scale to keep vocabulary and hidden widths in view.
      if (shape?.length && (useWeight || kind === 'embedding')) {
        size[1] *= 0.65 + Math.min(1.35, Math.log2(1 + shape[0]) / 8);
      }
      if (kind === 'attention' && shape?.length === 3) {
        size[1] = 0.85 + Math.min(2.1, Math.log2(1 + shape[0]) * 0.55);
      }
      const label = kind === 'expert' ? `专家 ${key.split(':')[1]} · ${representative.display_name}` : representative.display_name;
      blocks.push({ kind, label, op: representative, opIds: members.map(op => op.op_id),
        tensorId, position: [x, size[1] / 2, base + z], size });
      back = Math.max(back, base + z + size[2] / 2 + 0.6);
    }
    const depth = back - cursor;
    decks.push({ layer, label: layer === null ? stageNames[stage] ?? stage : `第 ${layer + 1} 层`,
      z: cursor + depth / 2, width, depth });
    cursor = back + 1.6;
  }
  const depth = decks.length ? cursor - 1.6 : 0;
  return { blocks, decks, bounds: { width: Math.max(0, ...decks.map(deck => deck.width)), depth,
    height: Math.max(0, ...blocks.map(block => block.size[1])), center: [0, 0, depth / 2] as Point3 } };
}
