import { create } from 'zustand';
import { api, fetchTensorSlice } from '../../api/client';
import { extendedApi } from '../../api/extended';
import type { TensorRef, Token, TraceSummary } from '../../types/api';

export const seasonPrompt = '春生，夏长，';
const totalSteps = 100;
const corpusId = 'seasons';

export interface Observation {
  trace: TraceSummary;
  embeddings: Float32Array;
  /** The target token's row in this trace's embedding table, not the live model. */
  weightRow: Float32Array;
  rawProbabilities: Float32Array;
  vectors: Float32Array;
  vectorTensor: TensorRef;
  width: number;
  attention: Float32Array[];
  targetProbability: number;
  prediction: string;
  tokens: Token[];
}

export interface Baseline {
  modelId: string;
  corpus: string;
  target: Token;
  before: Observation;
}

export interface Comparison extends Baseline {
  after: Observation;
}

export function nextCorpusToken(prefix: Token[], corpus: Token[]) {
  if (!prefix.length || prefix.some((token, i) => token.id !== corpus[i]?.id) || !corpus[prefix.length]) {
    throw new Error('语料与输入的分词边界不同，无法比较同一个预测目标。');
  }
  return corpus[prefix.length];
}

export async function readObservation(trace: TraceSummary, target: Token): Promise<Observation> {
  const output = (kind: string, layer: number | null) => {
    const op = trace.ops.find(item => item.op_type === kind && item.layer_idx === layer);
    const tensor = op && trace.tensors[op.outputs[0]?.tensor_id];
    if (!tensor) throw new Error('这次推理没有记录对比实验所需的张量。');
    return tensor;
  };
  const embedding = output('embed_lookup', null);
  const param = trace.ops.find(op => op.op_type === 'embed_lookup')?.params.find(p => p.param_name === 'model.embed_tokens.weight');
  const table = param && trace.tensors[param.tensor_id];
  const residual = output('residual.add_mlp', 0);
  const weights = output('attn.softmax_prob', 0);
  const probs = output('sampling.raw_probs', null);
  const count = trace.tokens.length;
  const width = residual.shape[1];
  if (!table || table.shape.length !== 2 || table.shape[1] !== width || target.id >= table.shape[0] ||
      probs.shape.length !== 1 || target.id >= probs.shape[0] || target.id < 0) {
    throw new Error('无法在这次记录里找到正确词元对应的权重和概率。');
  }
  if (residual.shape.length !== 2 || residual.shape[0] !== count || embedding.shape.length !== 2 ||
      embedding.shape[0] !== count || embedding.shape[1] !== width || weights.shape.length !== 3 ||
      weights.shape[1] !== count || weights.shape[2] !== count) throw new Error('两种观察所用的词元轴没有对齐。');

  // Keep the complete probability distribution. A learner's guess may fall
  // outside even the top 20 candidates in the untrained model.
  const [hidden, heads, lookup, row, raw] = await Promise.all([
    fetchTensorSlice(residual.tensor_id),
    Promise.all(Array.from({length: weights.shape[0]}, (_, head) =>
      fetchTensorSlice(weights.tensor_id, {fixed_axes: [head]}))),
    fetchTensorSlice(embedding.tensor_id),
    fetchTensorSlice(table.tensor_id, {fixed_axes: [target.id]}),
    fetchTensorSlice(probs.tensor_id),
  ]);
  if (raw.data.length !== probs.shape[0] || lookup.data.length !== count * width || row.data.length !== width ||
      hidden.data.length !== count * width || heads.some(slice => slice.data.length !== count * count)) {
    throw new Error('读取到的数值不完整，请重新读取这次推理。');
  }
  const targetProbability = raw.data[target.id];
  if (!Number.isFinite(targetProbability)) throw new Error('这次预测未得到有限概率。');
  return {
    trace, embeddings: lookup.data, weightRow: row.data, rawProbabilities: raw.data,
    vectors: hidden.data, vectorTensor: residual, width, attention: heads.map(slice => slice.data),
    targetProbability, prediction: trace.next_token.display, tokens: trace.tokens,
  };
}

interface ExperimentState {
  busy: boolean;
  message: string;
  error: string;
  completedSteps: number;
  baseline?: Baseline;
  result?: Comparison;
}

export const useSeasonExperiment = create<ExperimentState>(() => ({
  busy: false, message: '', error: '', completedSteps: 0,
}));

const store = useSeasonExperiment;
let run: {modelId?: string; sessionId?: string} = {};
let pending: Promise<void> | undefined;
let trainRequested = false;

function invalidateRun(): never {
  run = {};
  store.setState({baseline: undefined, completedSteps: 0});
  throw new Error('实验模型已被移除或更新。请重试，重新准备一个独立的四季模型。');
}

async function capture(modelId: string, steps: number) {
  const trace = await api.forward({model_id: modelId, text: seasonPrompt, add_bos: false,
    sampling: {do_sample: false, temperature: 1, repetition_penalty: 1}});
  if (trace.model_id !== modelId || (trace.training_steps != null && trace.training_steps !== steps) ||
      (trace.weight_origin && trace.weight_origin !== 'random')) invalidateRun();
  return trace;
}

async function prepare(): Promise<Baseline> {
  const corpus = (await extendedApi.corpora()).find(item => item.corpus_id === corpusId);
  if (!corpus) throw new Error('后端没有提供四季接龙语料。');
  const full = await api.tokenize(corpus.text, false, false);
  if (run.modelId && !(await api.models()).some(model => model.model_id === run.modelId)) run = {};
  if (!run.modelId) {
    const model = await api.loadModel({preset: 'minimind-micro', seed: 42, name: '四季接龙 · 对比实验'});
    run.modelId = model.model_id;
  }
  const modelId = run.modelId;
  store.setState({message: '正在读取训练前的向量、注意力和概率…'});
  const trace = await capture(modelId, 0);
  const target = nextCorpusToken(trace.tokens, full.tokens);
  const before = await readObservation(trace, target);
  return {modelId, corpus: corpus.text, target, before};
}

async function train(baseline: Baseline): Promise<Comparison> {
  const {modelId, before, target} = baseline;
  // The lesson can remain open while another workbench trains a model. Check
  // the experiment's own history before applying any more optimizer steps.
  const model = (await api.models()).find(item => item.model_id === modelId);
  if (!model) invalidateRun();
  // A lost response may still correspond to successful server updates.
  const existing = run.sessionId ? await extendedApi.getTrainingSession(run.sessionId) : undefined;
  if ((existing && existing.model_id !== modelId) ||
      (model.training_steps != null && model.training_steps !== (existing?.steps.length ?? 0))) invalidateRun();
  let session = existing ?? await extendedApi.createTrainingSession({
    model_id: modelId, corpus_id: corpusId, sample_prompt: seasonPrompt, total_steps: totalSteps,
    snapshot_interval: totalSteps, batch_size: 2, seq_len: 12, lr: 0.012,
  });
  run.sessionId = session.session_id;
  while (session.steps.length < totalSteps && session.status === 'paused') {
    const completed = session.steps.length;
    store.setState({completedSteps: completed, message: `正在训练四季接龙模型，已完成 ${completed} / ${totalSteps} 步…`});
    session = await extendedApi.stepTrainingSession(session.session_id, Math.min(10, totalSteps - completed));
    if (session.steps.length <= completed) throw new Error('训练没有推进，请检查会话后重试。');
  }
  if (session.steps.length !== totalSteps || session.status !== 'completed') throw new Error('实验会话未完成 100 步训练。');
  store.setState({completedSteps: totalSteps, message: '已完成 100 步，正在用相同输入再推理一次…'});
  const trace = await capture(modelId, totalSteps);
  if (trace.tokens.length !== before.tokens.length || trace.tokens.some((t,i) => t.id !== before.tokens[i].id)) {
    throw new Error('两次运行的词元不同，无法逐格对照。');
  }
  const after = await readObservation(trace, target);
  if (before.width !== after.width || before.attention.length !== after.attention.length ||
      before.rawProbabilities.length !== after.rawProbabilities.length) throw new Error('训练前后的张量形状不一致。');
  return {...baseline, after};
}

// StrictMode, the comparison dialog and the lesson share a single request.
// Only an explicit training action upgrades a pending observation to training.
function requestExperiment(trainModel: boolean): Promise<void> {
  const {baseline, result} = store.getState();
  if (result || (baseline && !trainModel)) return Promise.resolve();
  if (trainModel) trainRequested = true;
  if (pending) return pending;
  pending = Promise.resolve().then(async () => {
    try {
      const initial = baseline ?? await prepare();
      if (!baseline) store.setState({baseline: initial});
      if (trainRequested) store.setState({result: await train(initial)});
    } catch (reason) {
      store.setState({error: reason instanceof Error ? reason.message : String(reason)});
    } finally {
      trainRequested = false;
      pending = undefined;
      store.setState({busy: false, message: ''});
    }
  });
  store.setState({busy: true, error: '', message: baseline ? '正在读取训练进度…' : '正在准备四季接龙语料…'});
  return pending;
}

export function prepareSeasonExperiment() {
  return requestExperiment(false);
}

export function startSeasonExperiment() {
  return requestExperiment(true);
}
