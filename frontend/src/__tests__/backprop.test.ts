import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import type { TensorRef, Token } from '../types/api';
import type { AdamWCellResult, BackwardOpRecord, TrainingSessionSummary, TrainingStepMetric } from '../types/extended';
import { adamwMatrices, formatAdamWTerms } from '../components/backprop/adamw';
import { orderedBackwardOps, tokenLossRows } from '../components/backprop/backwardTape';
import { appendTrainingMetric, LiveTrainingPanel, trainingViewFromSummary } from '../components/backprop/LiveTrainingPanel';
import { normalizeSnapshotSteps, snapshotIndex } from '../components/backprop/snapshotIndex';
import { planeCoordinate, TensorPlaneViewer } from '../components/backprop/TensorPlaneViewer';
import { readVectorColumns, VectorValues } from '../components/backprop/VectorValues';
import { buildTrainingGraph, trainingPath } from '../components/backprop/trainingGraph';
import { trainingLinks } from '../components/backprop/TrainingLayerNetwork';
import { LossRule, ModuleRule } from '../components/backprop/TrainingFormula';
import BackpropWorkbench from '../workbenches/BackpropWorkbench';

function inputMarkup(form: string, name: string) {
  const input = form.match(/<input\b[^>]*>/g)?.find(tag => tag.includes(`name="${name}"`));
  if (!input) throw new Error(`缺少输入字段 ${name}`);
  return input;
}

describe('工作台初始训练配置', () => {
  it('从反传预览打开工作台，真实写回开关默认关闭', () => {
    const html = renderToStaticMarkup(createElement(BackpropWorkbench));
    expect(html).toContain('value="我爱数学，数学很有趣"');
    expect(inputMarkup(html, 'apply_update')).not.toMatch(/\bchecked\b/);
    expect(inputMarkup(html, 'lr')).toContain('value="0.001"');
  });
  it('实时训练默认计划 120 步，每 10 步保存检查点并以“春”续写', () => {
    const html = renderToStaticMarkup(createElement(LiveTrainingPanel));
    expect(inputMarkup(html, 'total_steps')).toContain('value="120"');
    expect(inputMarkup(html, 'snapshot_interval')).toContain('value="10"');
    expect(inputMarkup(html, 'sample_prompt')).toContain('value="春"');
    expect(inputMarkup(html, 'snapshot_layer')).toContain('min="1"');
    expect(inputMarkup(html, 'snapshot_layer')).toContain('value="1"');
  });
});

function operation(index: number, name: string, input: string | null): BackwardOpRecord {
  return {
    op_index: index, op_id: name, name, layer_idx: null, block: name, formula_latex: '', zh_explain: '',
    grad_input_tensor_id: input, grad_output_tensor_id: name + ':out', param_grads: [],
  };
}

describe('训练流程图', () => {
  it('各前向模块的公式可排版，专家前馈使用路由权重', () => {
    for (const name of ['embed_tokens','input_ln','self_attn','post_ln','mlp','final_norm','lm_head','loss']) {
      const html=renderToStaticMarkup(createElement(ModuleRule,{op:operation(0,name,null),backward:false}));
      expect(html).toContain('katex-mathml');
      expect(html).not.toContain('katex-error');
    }
    const op=operation(0,'mlp',null);
    op.param_grads.push({param_name:'model.layers.0.mlp.experts.0.up_proj.weight',
      grad_tensor_id:'gradient',grad_l2_norm:0,grad_max_abs:0});
    const html=renderToStaticMarkup(createElement(ModuleRule,{op,backward:false}));
    expect(html).toContain('路由权重');
    expect(html).not.toContain('katex-error');
  });
  it('从句末切换到损失时使用最后一对有效目标，概率下溢时保留后端损失', () => {
    const tokens=['我','爱','数学'].map((display,id)=>({id,token:display,display,byte_length:0,utf8_bytes:[]}));
    const result={tokens,per_token_loss:[
      {target_token:tokens[1],target_prob:.5,nll_loss:.693147},
      {target_token:tokens[2],target_prob:0,nll_loss:120},
    ]};
    const html=renderToStaticMarkup(createElement(LossRule,{result,position:2}));
    expect(html).toContain('读到「爱」后预测「数学」');
    expect(html).toContain('120.000000');
    expect(html).not.toContain('Infinity');
  });
  it('注意力的词元路径在反传时调转方向，逐词元模块始终只连同一位置', () => {
    const ops = ['input_ln', 'self_attn', 'post_ln', 'mlp'].map((block, i) => operation(i, block, null));
    const positions = [4, 5, 6];
    const forward = trainingLinks(ops, positions, 'forward');
    const backward = trainingLinks([...ops].reverse(), positions, 'backward');
    expect(forward.filter(link => link.column === 0)).toHaveLength(6);
    expect(forward).toContainEqual({column: 0, from: 4, to: 6});
    expect(forward).not.toContainEqual({column: 0, from: 6, to: 4});
    expect(backward).toContainEqual({column: 2, from: 6, to: 4});
    expect(backward).not.toContainEqual({column: 2, from: 4, to: 6});
    expect(forward.filter(link => link.column > 0).every(link => link.from === link.to)).toBe(true);
  });
  it('从梯度分流至两路动量，和旧权重共同决定更新', () => {
    const graph = buildTrainingGraph();
    expect(graph.children?.map(node => node.id)).toEqual(['forward', 'loss', 'backward', 'update']);
    const update = trainingPath(graph, ['update']).at(-1)!;
    expect(update.edges).toEqual([
      { source: 'gradient', target: 'first' }, { source: 'gradient', target: 'second' },
      { source: 'first', target: 'apply' }, { source: 'second', target: 'apply' }, { source: 'old', target: 'apply' },
    ]);
    expect(trainingPath(graph, ['update', 'second']).at(-1)?.readout).toEqual({ kind: 'optimizer', field: 'second' });
    expect(trainingPath(graph, ['update']).at(-1)?.children).toHaveLength(5);
  });

  it('相同名称的模块按真实层分置，前向及反向按各自记录顺序连接', () => {
    const embed = { ...operation(4, 'embedding', null), block: 'embed_tokens' };
    const makeAttention = (index: number, layer: number) => ({
      ...operation(index, 'layer.' + layer + '.attn', 'in'), block: 'self_attn', layer_idx: layer,
    });
    const last = makeAttention(2, 1), first = makeAttention(3, 0);
    const loss = operation(0, 'loss', 'logits');
    const result = { backward_ops: [embed, last, first, loss], tensors: {}, total_loss: 5,
      aux_loss: 0.01 };
    const graph = buildTrainingGraph(result);
    const groups = (id: string) => trainingPath(graph, [id]).at(-1)?.children?.map(node => node.id);
    expect(groups('forward')).toEqual(['embedding', 'layer-0', 'layer-1']);
    expect(groups('backward')).toEqual(['loss', 'layer-1', 'layer-0', 'embedding']);
    expect(trainingPath(graph, ['backward', 'layers']).at(-1)?.id).toBe('layer-1');
    expect(trainingPath(graph, ['forward', 'layer-0', first.op_id]).at(-1)?.readout)
      .toEqual({ kind: 'module', direction: 'forward', op: first });
    expect(trainingPath(graph, ['backward', 'layer-1', last.op_id]).at(-1)?.readout)
      .toEqual({ kind: 'module', direction: 'backward', op: last });
    expect(trainingPath(graph, ['loss', 'scores']).at(-1)?.readout)
      .toEqual({ kind: 'module', direction: 'forward', side: 'input', op: loss });
    expect(trainingPath(graph, ['loss']).at(-1)?.edges).toContainEqual({ source: 'aux', target: 'total' });
  });

  it('模型及记录更换后回到仍然存在的最近一张图', () => {
    const graph = buildTrainingGraph();
    expect(trainingPath(graph, ['backward', 'layer-7', 'absent']).map(node => node.id))
      .toEqual(['training', 'backward']);
  });
});

describe('反向执行磁带', () => {
  it('按反向执行序号从损失走到词嵌入，并保留输入梯度缺失的信息', () => {
    const loss = operation(0, 'loss', '∂logits'), projection = operation(1, 'lm_head', '∂hidden');
    const embedding = operation(12, 'embed_tokens', null);
    const input = Object.freeze([embedding, loss, projection]);
    expect(orderedBackwardOps(input)).toEqual([loss, projection, embedding]);
    expect(input[0].grad_input_tensor_id).toBeNull();
  });

  it('逐位置把前缀末词元与后端返回的下一词元、概率和 NLL 对齐', () => {
    const tokens: Token[] = ['<BOS>', '春', '春'].map((display, i) => ({
      id: i === 0 ? 1 : 2, display, token: display, byte_length: 3, utf8_bytes: [],
    }));
    // A float32 target probability can underflow to zero while cross-entropy stays finite.
    const losses = [
      { target_token: tokens[1], target_prob: 0.5, nll_loss: 0.6931471824645996 },
      { target_token: tokens[2], target_prob: 0, nll_loss: 120 },
    ];
    expect(tokenLossRows(tokens, losses)).toEqual([
      { ...losses[0], contextToken: tokens[0], position: 0 },
      { ...losses[1], contextToken: tokens[1], position: 1 },
    ]);
    expect(tokenLossRows(tokens, [])).toEqual([]);
  });

  it('从零维张量的实测统计呈现标量梯度', () => {
    const stats = {
      numel: 1, finite_count: 1, min: 0.375, max: 0.375, neg_inf_count: 0, pos_inf_count: 0, nan_count: 0,
      mean: 0.375, std: 0, l1_norm: 0.375, l2_norm: 0.375, abs_max: 0.375, zero_ratio: 0,
      quantiles: {}, histogram: { bin_edges: [], counts: [] }, top_pos: [], top_neg: [],
    };
    const tensor: TensorRef = { tensor_id: 'b:seed', name: 'seed', role: 'gradient', shape: [],
      axis_names: [], dtype: 'float32', stats };
    const render = (ref: TensorRef) => renderToStaticMarkup(createElement(TensorPlaneViewer, { tensor: ref, title: '起始梯度' }));
    expect(render(tensor)).toContain('>0.375</output>');
    expect(render({ ...tensor, stats: { ...stats, min: null, finite_count: 0, neg_inf_count: 1 } })).toContain('>−∞</output>');
  });
});

describe('AdamW 单元格', () => {
  it('同一坐标页逐列读取更新前、梯度、实际变化和更新后的二进制值', async () => {
    const fields = ['w_old', 'grad', 'delta_w', 'w_new'];
    const data = [[1, 2], [0.03, -0.02], [-0.01, 0.01], [0.99, 2.01]];
    const columns = fields.map(label => ({
      label, tensor: { tensor_id: 'bwd_page:' + label, shape: [10, 18], axis_names: ['row', 'column'] } as TensorRef,
    }));
    const fetch = vi.fn((path: string) => {
      const url = new URL(path, 'http://localhost');
      const id = decodeURIComponent(url.pathname.split('/')[3]);
      expect(JSON.parse(url.searchParams.get('fixed_axes')!)).toEqual([7]);
      expect(url.searchParams.get('col_start')).toBe('16');
      expect(url.searchParams.get('col_end')).toBe('18');
      const values = data[columns.findIndex(col => col.tensor.tensor_id === id)];
      return Promise.resolve(new Response(Float32Array.from(values).buffer, { headers: {
        'X-Tensor-Id': id, 'X-Tensor-Shape': '10,18', 'X-Slice-Shape': '2', 'X-Slice-Offsets': '16',
        'X-Tensor-Dtype': 'float32', 'X-Min-Finite': '', 'X-Max-Finite': '',
      } }));
    });
    vi.stubGlobal('fetch', fetch);
    try {
      const result = await readVectorColumns(columns, [7], 16);
      expect(result).toEqual(data.map(row => Float32Array.from(row)));
      expect(fetch).toHaveBeenCalledTimes(4);
    } finally { vi.unstubAllGlobals(); }
  });

  it('默认打开句中首个词元的真实嵌入行和正确预测目标的词表维度', () => {
    const tokens = [{ id: 19, display: '春' }, { id: 27, display: '风' }] as Token[];
    const tensor = { tensor_id: 'b:old', shape: [30, 18], axis_names: ['row', 'column'] } as TensorRef;
    const embedding = renderToStaticMarkup(createElement(VectorValues, { columns: [{ label: '权重', tensor }], tokens, tokenRows: true }));
    expect(embedding).toContain('value="19"');
    const logits = { ...tensor, shape: [1, 2, 30], axis_names: ['batch', 'token', 'feature'] };
    const projection = renderToStaticMarkup(createElement(VectorValues, {
      columns: [{ label: '词表分数', tensor: logits }], tokens, tokenIndex: 0, vocabulary: true,
    }));
    expect(projection).toContain('定位正确词元「风」');
    expect(projection).toContain('词表分数的矩阵定位');
    expect(projection).toContain('查看向量数值');
    expect(projection).not.toContain('末轴维度');
    expect(projection).not.toContain('<table');
  });

  it('六个视图依次绑定后端的六个张量', () => {
    expect(adamwMatrices.map(matrix => matrix.field)).toEqual([
      'w_old_tensor_id', 'grad_tensor_id', 'm_tensor_id', 'v_tensor_id', 'delta_w_tensor_id', 'w_new_tensor_id',
    ]);
  });

  it('向量、矩阵和固定批次的平面分别映射到原始坐标', () => {
    expect(planeCoordinate(1, [], 0, 9)).toEqual([9]);
    expect(planeCoordinate(2, [], 3, 7)).toEqual([3, 7]);
    expect(planeCoordinate(3, [2], 3, 7)).toEqual([2, 3, 7]);
  });

  it('逐项保留响应的数值精度、各项符号及实际权重差', () => {
    const cell: AdamWCellResult = {
      w_old: 1, grad: -0, m: -1e-19, v: 1e-38, m_hat: -1.23456789e-18, v_hat: 1e-35,
      weight_decay_term: -0.00001, adam_step_term: 3e-16, delta_w: -0.000010013580322265625,
      w_new: 0.9999899864196777, lr: 0.001, beta1: 0.9, beta2: 0.999, eps: 1e-8, step_num: 1,
      weight_decay: 0.01, verification_error: 0, formula_substituted: '',
    };
    expect(Object.fromEntries(formatAdamWTerms(cell).map(term => [term.field, term.value]))).toEqual({
      w_old: '1', grad: '−0', m: '-1e-19', v: '1e-38', m_hat: '-1.23456789e-18', v_hat: '1e-35',
      weight_decay_term: '-0.00001', adam_step_term: '3e-16', delta_w: '-0.000010013580322265625',
      w_new: '0.9999899864196777',
    });
  });
});

describe('检查点时间轴', () => {
  it('按数值排序、去重并保留不在保存间隔上的最后一步', () => {
    const steps = Object.freeze([20, 10, 20, -1, NaN, 15.5, 23, Infinity]);
    expect(normalizeSnapshotSteps(steps)).toEqual([10, 20, 23]);
    expect(steps[0]).toBe(20);
  });

  it('空时间轴没有索引，跟随模式定位至最新快照', () => {
    expect(snapshotIndex([], null)).toBe(-1);
    expect(snapshotIndex([], 0)).toBe(-1);
    expect(snapshotIndex([0], null)).toBe(0);
    expect(snapshotIndex([0, 10, 20], null)).toBe(2);
  });

  it.each([[0, 0], [10, 0], [11, 0], [20, 1], [35, 2]])('请求第 %i 步时索引为 %i', (step, expected) => {
    expect(snapshotIndex([10, 20, 23], step)).toBe(expected);
  });
});

describe('从训练摘要切换到实时推流', () => {
  const first: TrainingStepMetric = {
    step: 1, loss: 5, lr: 0.001, grad_norm: 1.2, tokens_per_sec: 64, sample_text: '春风', snapshot_saved: true,
  };
  const summary: TrainingSessionSummary = {
    session_id: 'session', model_id: 'model', config: {}, status: 'running', device: 'cuda:0', error: null,
    latest: first, steps: [1], losses: [5], lrs: [0.001], grad_norms: [1.2], samples: ['春风'],
    snapshots: [{ step: 1, snapshot_id: 's1', layer_idx: 0, tensors: {} }],
  };
  it('忽略 WebSocket 重放的历史步，保留摘要中的快照', () => {
    const view = trainingViewFromSummary(summary);
    expect(appendTrainingMetric(view, first)).toBe(view);
    expect(view.snapshotSteps).toEqual([1]);
  });
  it('新步按同一索引追加实测指标和续写，只在后端报告保存时推进快照', () => {
    const second = { ...first, step: 2, loss: 4.25, lr: 0.0009, grad_norm: 0.7,
      sample_text: '春日', tokens_per_sec: 80, snapshot_saved: false };
    const view = appendTrainingMetric(trainingViewFromSummary(summary), second);
    expect(view).toMatchObject({
      latest: second, steps: [1, 2], losses: [5, 4.25], lrs: [0.001, 0.0009], grad_norms: [1.2, 0.7],
      samples: ['春风', '春日'], snapshotSteps: [1],
    });
    expect(appendTrainingMetric(view, { ...second, step: 3, snapshot_saved: true }).snapshotSteps).toEqual([1, 3]);
    expect(summary.steps).toEqual([1]);
  });
});
