import { afterEach, expect, it, vi } from 'vitest';
import * as client from '../api/client';
import { nextCorpusToken, prepareSeasonExperiment, readObservation, startSeasonExperiment, useSeasonExperiment } from '../components/common/seasonExperiment';
import { weightLabel } from '../components/common/ModelLearningNote';
import type { ModelSummary, Token, TraceSummary } from '../types/api';
import { extendedApi } from '../api/extended';
import type { TrainingSessionSummary } from '../types/extended';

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

const target = token(83,'秋');
const prefix = [token(4,'春')];

function capture(steps = 0) {
  const op = (op_type: string, layer_idx: number | null, id: string) => ({
    op_type, layer_idx, outputs: [{slot:'out', tensor_id:id}],
  });
  const tensor = (tensor_id: string, shape: number[]) => ({tensor_id, shape});
  const param = 'tr_' + steps + ':param:model.embed_tokens.weight';
  return {
    tokens: prefix, next_token: {display:'夏'}, model_id: 'independent', training_steps:steps,
    ops:[
      {...op('embed_lookup', null, 'embedding'), params:[{param_name:'model.embed_tokens.weight', tensor_id:param}]},
      op('residual.add_mlp', 0, 'hidden'), op('attn.softmax_prob', 0, 'heads'),
      op('sampling.final_probs', null, 'filtered'), op('sampling.raw_probs', null, 'raw'),
    ],
    tensors: {
      hidden:tensor('hidden',[1,2]), heads:tensor('heads',[2,1,1]), raw:tensor('raw',[100]),
      embedding:tensor('embedding',[1,2]), [param]:tensor(param,[100,2]),
    },
  } as unknown as TraceSummary;
}

function mockSlices() {
  const raw = new Float32Array(100);
  raw[target.id] = .0004;
  const slices: Record<string,Float32Array> = {
    raw, embedding:Float32Array.of(.04,.03), hidden:Float32Array.of(.25,-.75),
    'tr_0:param:model.embed_tokens.weight':Float32Array.of(.11,.22),
    'tr_100:param:model.embed_tokens.weight':Float32Array.of(.13,.24),
  };
  return vi.spyOn(client, 'fetchTensorSlice').mockImplementation(async (id, options) => ({
    tensorId:id, tensorShape:[], sliceShape:[], offsets:[], minFinite:null, maxFinite:null,
    data:id === 'heads' ? Float32Array.of((options?.fixed_axes as number[])[0] + 1) : slices[id],
  }));
}

it('读真实的嵌入表目标行、输入、隐藏向量、各注意力头和完整词表概率', async () => {
  const slice = mockSlices();
  const trace = capture();
  const measured = await readObservation(trace, target);
  expect(measured.trace).toBe(trace);
  expect(slice).toHaveBeenCalledWith('tr_0:param:model.embed_tokens.weight', {fixed_axes:[83]});
  expect(slice).toHaveBeenCalledWith('heads',{fixed_axes:[1]});
  expect(slice).not.toHaveBeenCalledWith('filtered');
  expect(measured.targetProbability).toBe(Math.fround(.0004));
  expect(measured.rawProbabilities).toHaveLength(100);
  expect(measured.rawProbabilities[83]).toBe(measured.targetProbability);
  expect(measured.embeddings).toEqual(Float32Array.of(.04,.03));
  expect(measured.weightRow).toEqual(Float32Array.of(.11,.22));
  expect([...measured.vectors]).toEqual([.25,-.75]);
  expect(measured.attention.map(a => a[0])).toEqual([1,2]);
});

it('只预览时不训练；重复点击和丢失的响应不会把 100 步多算一次', async () => {
  mockSlices();
  let steps = 0;
  const model = () => ({model_id:'independent', training_steps:steps}) as ModelSummary;
  const session = () => ({
    session_id: 'lesson', model_id: 'independent', status: steps === 100 ? 'completed' : 'paused',
    steps:Array.from({length:steps},(_,i)=>i+1),
  }) as TrainingSessionSummary;
  vi.spyOn(extendedApi, 'corpora').mockResolvedValue([{corpus_id:'seasons', name:'四季接龙', text:'春秋'}]);
  vi.spyOn(client.api, 'tokenize').mockResolvedValue({tokens:[...prefix,target],merges:[]});
  vi.spyOn(client.api, 'models').mockImplementation(async () => [{...model(),model_id:'user'},model()]);
  const load = vi.spyOn(client.api, 'loadModel').mockResolvedValue(model());
  const forward = vi.spyOn(client.api, 'forward').mockImplementation(async () => capture(steps));
  const create = vi.spyOn(extendedApi, 'createTrainingSession').mockImplementation(async () => session());
  const resume = vi.spyOn(extendedApi, 'getTrainingSession').mockImplementation(async () => session());
  const advance = vi.spyOn(extendedApi, 'stepTrainingSession').mockImplementation(async (_, n=1) => {
    steps += n;
    if (steps===20) throw new Error('响应丢失');
    return session();
  });
  await Promise.all([prepareSeasonExperiment(), prepareSeasonExperiment()]);
  const before = useSeasonExperiment.getState().baseline!.before;
  expect(before.trace.training_steps).toBe(0);
  expect(create).not.toHaveBeenCalled();
  expect(advance).not.toHaveBeenCalled();
  expect(forward).toHaveBeenCalledTimes(1);

  await Promise.all([startSeasonExperiment(), startSeasonExperiment()]);
  expect(useSeasonExperiment.getState()).toMatchObject({error:'响应丢失',busy:false,completedSteps:10});
  await prepareSeasonExperiment();
  expect(steps).toBe(20);
  await Promise.all([startSeasonExperiment(), startSeasonExperiment()]);
  await startSeasonExperiment();
  const result = useSeasonExperiment.getState().result!;
  expect(load).toHaveBeenCalledTimes(1);
  expect(forward).toHaveBeenCalledTimes(2);
  expect(create).toHaveBeenCalledTimes(1);
  expect(create).toHaveBeenCalledWith(expect.objectContaining({model_id:'independent'}));
  expect(resume).toHaveBeenCalledWith('lesson');
  expect(advance).toHaveBeenCalledTimes(10);
  expect(useSeasonExperiment.getState()).toMatchObject({error:'',busy:false,completedSteps:100});
  expect(result.before).toBe(before);
  expect(result.after.trace.training_steps).toBe(100);
  expect(result.before.weightRow).toEqual(Float32Array.of(.11,.22));
  expect(result.after.weightRow).toEqual(Float32Array.of(.13,.24));
});
