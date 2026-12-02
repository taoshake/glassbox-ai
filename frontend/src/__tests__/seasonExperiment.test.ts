import { afterEach, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import { nextCorpusToken, readObservation } from '../components/common/seasonExperiment';
import { weightLabel } from '../components/common/ModelLearningNote';
import type { Token, TraceSummary } from '../types/api';

afterEach(() => vi.restoreAllMocks());
const token = (id: number, s: string): Token => ({id, token: s, display: s, utf8_bytes: [], byte_length: 0});

it('只有来源和写回步数均已知时才能认定未训练', () => {
  expect(weightLabel({weight_origin: 'random', training_steps: 0})).toBe('未训练 · 随机权重');
  expect(weightLabel({weight_origin: 'checkpoint', training_steps: 0})).toBe('已载入权重文件');
  expect(weightLabel({weight_origin: 'random', training_steps: 100})).toContain('100 步');
  expect(weightLabel({surgery_edited: true, weight_origin: 'random', training_steps: 0})).toContain('干预');
  expect(weightLabel()).toContain('未记录');
});

it('根据完整语料的实际分词确定比较目标，拒绝错位的词元', () => {
  const a = token(12, '春'), b = token(19, '生');
  expect(nextCorpusToken([a], [a,b])).toBe(b);
  expect(() => nextCorpusToken([b], [a,b])).toThrow('分词边界');
});

it('两次读同一目标的原始概率，保留向量和每个注意力头的 float32 切片', async () => {
  const op = (op_type: string, layer_idx: number | null, id: string) => ({
    op_type, layer_idx, outputs: [{slot:'out', tensor_id:id}],
  });
  const tensor = (tensor_id: string, shape: number[]) => ({tensor_id, shape});
  const trace = {tokens:[token(4,'春')], next_token: {display:'夏'}, ops:[
    op('residual.add_mlp', 0, 'hidden'), op('attn.softmax_prob', 0, 'heads'),
    op('sampling.final_probs', null, 'filtered'), op('sampling.raw_probs', null, 'raw'),
  ], tensors: {hidden:tensor('hidden',[1,2]), heads:tensor('heads',[2,1,1]), raw:tensor('raw',[100])}} as unknown as TraceSummary;
  const slice = vi.spyOn(client, 'fetchTensorSlice').mockImplementation(async (id, options) => ({
    tensorId:id, tensorShape:[], sliceShape:[], offsets:[], minFinite:null, maxFinite:null,
    data:id === 'hidden' ? Float32Array.of(.25,-.75) : Float32Array.of((options?.fixed_axes as number[])[0] + 1),
  }));
  const value = vi.spyOn(client.api, 'value').mockResolvedValue({tensor_id:'raw', coord:[83], value:.0004, special:null});
  const measured = await readObservation(trace, token(83,'秋'));
  expect(value).toHaveBeenCalledWith('raw',[83]);
  expect(slice).toHaveBeenCalledWith('heads',{fixed_axes:[1]});
  expect(measured.targetProbability).toBe(.0004);
  expect([...measured.vectors]).toEqual([.25,-.75]);
  expect(measured.attention.map(a => a[0])).toEqual([1,2]);
});
