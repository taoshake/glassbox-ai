import { describe, expect, it } from 'vitest';
import { groupParameters } from '../components/params/ParamTree';
import { buildSurgeryRequest } from '../components/params/SurgeryStudioPanel';
import type { ForwardRequest, ParameterInfo } from '../types/api';
import type { SurgeryRequest, WeightEdit } from '../types/extended';
import { validateArchitecture, type ArchitectureConfig } from '../workbenches/ModelHubWorkbench';
import { previewStride, selectedWeight, weightCoordinate } from '../workbenches/ParamsWorkbench';

function parameter(name: string, layer: number | null, shape: number[], tiedTo: string | null = null): ParameterInfo {
  return {
    tensor_id: `model:param:${name}`, name, param_name: name, role: 'parameter', layer_idx: layer,
    module_group: name.slice(0, name.lastIndexOf('.')), shape, tied_to: tiedTo,
    dtype: 'float32', axis_names: shape.length === 1 ? ['hidden'] : ['row', 'column'],
    numel: shape.reduce((a, b) => a * b, 1), stats: null,
  };
}

const embed = parameter('model.embed_tokens.weight', null, [6400, 768]);
const output = parameter('lm_head.weight', null, embed.shape, embed.param_name);
const query = parameter('model.layers.2.self_attn.q_proj.weight', 2, [32, 32]);
const norm = parameter('model.layers.2.input_layernorm.weight', 2, [32]);
const denseGate = parameter('model.layers.2.mlp.gate_proj.weight', 2, [64, 32]);
const router = parameter('model.layers.10.mlp.gate.weight', 10, [4, 32]);
const expert = parameter('model.layers.10.mlp.experts.3.up_proj.weight', 10, [64, 32]);
const final = parameter('model.norm.weight', null, [32]);
const parameters = [output, expert, router, final, denseGate, query, norm, embed];

describe('参数目录', () => {
  it('按模型的执行顺序和数值层号分组，保留共享权重的每个名称', () => {
    const groups = groupParameters(parameters);
    expect(groups.map(g => g.title)).toEqual([
      '词嵌入 (Embedding)', '第 3 层', '第 11 层', '最终归一化 (Final Norm)', '语言模型头 (LM Head)',
    ]);
    expect(groups[1].branches.map(b => b.items)).toEqual([[norm], [query], [denseGate]]);
    expect(groups[2].branches).toEqual([{ title: '混合专家 (MoE)', items: [expert, router] }]);
    expect(groups.at(-1)!.branches[0].items[0].tied_to).toBe(embed.param_name);
    expect(groups.flatMap(g => g.branches.flatMap(b => b.items))).toHaveLength(parameters.length);
  });
  it('查找共享来源、模块名称及本地化分组，忽略大小写', () => {
    const hits = (term: string) => groupParameters(parameters, term).flatMap(g => g.branches.flatMap(b => b.items));
    expect(hits('  EMBED_TOKENS ')).toEqual([embed, output]);
    expect(hits('混合专家')).toEqual([expert, router]);
    expect(hits('q_proj')).toEqual([query]);
    expect(hits('不存在的模块')).toEqual([]);
  });
  it('保留尚未识别的 state_dict 字段', () => {
    const extra = parameter('model.adapter.weight', null, [32, 32]);
    expect(groupParameters([extra])[0].branches[0].items).toEqual([extra]);
  });
});

describe('从预览定位原始单元格', () => {
  it('大矩阵按预算取样，行列映射到原权重，1× 保留全部坐标', () => {
    const step = previewStride(embed.shape);
    expect(step).toBeGreaterThan(1);
    expect(embed.shape.reduce((n, dim) => n * Math.ceil(dim / step), 1)).toBeLessThanOrEqual(262_144);
    expect(weightCoordinate(embed.shape, 10, 3, step)).toEqual([10 * step, 3 * step]);
    expect(weightCoordinate(embed.shape, 6399, 767, 1)).toEqual([6399, 767]);
  });
  it('向量使用单轴坐标，微型矩阵默认无损', () => {
    expect(previewStride(query.shape)).toBe(1);
    expect(weightCoordinate(norm.shape, 0, 3, 2)).toEqual([6]);
  });
  it.each([1, 2])('热力图和数值表共用的选格逻辑保留首格及其零值（步长 %i）', step => {
    const data = Float32Array.of(0, -1, 2, 3);
    const coord = weightCoordinate(query.shape, 0, 0, step);
    expect(selectedWeight(coord, step, 2, data)).toEqual({ selected: [0, 0], value: 0 });
    expect(selectedWeight(null, step, 2, data)).toEqual({ selected: null, value: undefined });
  });
});

const architecture: ArchitectureConfig = {
  hidden_size: 32, num_hidden_layers: 2, num_attention_heads: 4, num_key_value_heads: 2,
  intermediate_size: 64, num_experts: 4, num_experts_per_tok: 2, use_moe: true,
  rope_theta: 1e6, inference_rope_scaling: false, tie_word_embeddings: true,
};

describe('自定义 MiniMind 结构', () => {
  it('接受分组查询注意力和合法稀疏专家配置', () => {
    expect(validateArchitecture(architecture)).toEqual([]);
    expect(validateArchitecture({ ...architecture, use_moe: false, inference_rope_scaling: true })).toEqual([]);
  });
  it.each([
    [{ hidden_size: 33 }, '隐藏维度'],
    [{ num_key_value_heads: 3 }, '键值头数'],
    [{ num_attention_heads: 0 }, '注意力头数'],
    [{ num_hidden_layers: 2.5 }, '解码器层数'],
    [{ num_experts_per_tok: 5 }, '专家总数'],
    [{ hidden_size: 36 }, '偶数'],
    [{ inference_rope_scaling: true, rope_theta: 1 }, 'YaRN'],
  ] as const)('拒绝无效配置 %j', (change, reason) => {
    expect(validateArchitecture({ ...architecture, ...change }).join(' ')).toContain(reason);
  });
});

const forward: ForwardRequest = { model_id: 'mdl', text: '数学', add_bos: true, sampling: { seed: 7, do_sample: false } };
type Edits = Pick<SurgeryRequest, 'weight_edits' | 'activation_edits' | 'ablations'>;
const single: WeightEdit = { param_name: query.param_name, coord: [1, 0], mode: 'add', value: -0.5 };

describe('双轨手术请求', () => {
  it('构建相同输入的双轨请求，保留多步编辑顺序、向量坐标、整张量和零号消融目标', () => {
    const edits: Edits = {
      weight_edits: [single, { ...single, mode: 'scale', value: 2 }, { param_name: norm.param_name, coord: [0], mode: 'set', value: 0 }],
      activation_edits: [
        { op_type: 'embed_lookup', layer_idx: null, coord: null, mode: 'add', value: 1 },
        { op_type: 'residual.add_attn', layer_idx: 0, coord: [0, 2], mode: 'scale', value: -1 },
      ],
      ablations: [{ kind: 'head', layer_idx: 0, head_idx: 0 }, { kind: 'expert', layer_idx: 1, expert_idx: 0 }, { kind: 'mlp', layer_idx: 1 }],
    };
    const request = buildSurgeryRequest(forward, edits);
    expect(request).toEqual({ ...forward, ...edits });
    expect(request.weight_edits[0].coord).not.toBe(single.coord);
    expect(request.activation_edits[1].coord).not.toBe(edits.activation_edits[1].coord);
    expect(request.ablations[0]).not.toBe(edits.ablations[0]);
    expect(request.sampling).not.toBe(forward.sampling);
  });
  it.each([NaN, Infinity, -Infinity, 1e39])('拒绝超出有限 float32 的编辑值 %s', value => {
    expect(() => buildSurgeryRequest(forward, {
      weight_edits: [{ ...single, value }], activation_edits: [], ablations: [],
    })).toThrow(/float32/);
  });
  it.each([{ coord: [] }, { coord: [0.5, 0] }, { coord: [-1, 0] }])('拒绝无效权重坐标 $coord', ({ coord }) => {
    expect(() => buildSurgeryRequest(forward, {
      weight_edits: [{ ...single, coord }], activation_edits: [], ablations: [],
    })).toThrow();
  });
  it('消融必须包含对应头或专家编号', () => {
    for (const kind of ['head', 'expert'] as const) {
      expect(() => buildSurgeryRequest(forward, {
        weight_edits: [], activation_edits: [], ablations: [{ kind, layer_idx: 0 }],
      })).toThrow();
    }
  });
});
