import { create } from 'zustand';
import { api, fetchTensorSlice } from '../../api/client';
import { extendedApi } from '../../api/extended';
import type { TensorRef, Token, TraceSummary } from '../../types/api';

export const seasonPrompt = '春生，夏长，';
const totalSteps = 100;

export interface Observation {
  vectors: Float32Array;
  vectorTensor: TensorRef;
  width: number;
  attention: Float32Array[];
  targetProbability: number;
  prediction: string;
  tokens: Token[];
}
interface Comparison {
  modelId: string;
  corpus: string;
  target: Token;
  before: Observation;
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
  const residual = output('residual.add_mlp', 0);
  const weights = output('attn.softmax_prob', 0);
  // Read the same target out of the full vocabulary on both runs, even if it
  // was absent from the top candidates or would be removed by sampling.
  const probs = output('sampling.raw_probs', null);
  const count = trace.tokens.length;
  if (residual.shape.length !== 2 || residual.shape[0] !== count || weights.shape.length !== 3 ||
    weights.shape[1] !== count || weights.shape[2] !== count) throw new Error('两种观察所用的词元轴没有对齐。');
  const [hidden, heads, probability] = await Promise.all([
    fetchTensorSlice(residual.tensor_id),
    Promise.all(Array.from({length: weights.shape[0]}, (_, head) =>
      fetchTensorSlice(weights.tensor_id, {fixed_axes: [head]}))),
    api.value(probs.tensor_id, [target.id]),
  ]);
  if (probability.value === null) throw new Error('这次预测未得到有限概率。');
  return {vectors: hidden.data, vectorTensor: residual, width: residual.shape[1], attention: heads.map(slice => slice.data),
    targetProbability: probability.value, prediction: trace.next_token.display, tokens: trace.tokens};
}

interface ExperimentState { busy: boolean; message: string; error: string; result?: Comparison }
export const useSeasonExperiment = create<ExperimentState>(() => ({busy: false, message: '', error: ''}));
// The demonstration owns a fresh model. Keep its exact baseline in memory
// before applying any optimizer step; a visit to another workbench may unmount the UI.
let run: {modelId?: string; before?: Observation; sessionId?: string} = {};

export async function startSeasonExperiment() {
  const store = useSeasonExperiment;
  if (store.getState().busy || store.getState().result) return;
  store.setState({busy: true, error: '', message: '正在准备四季接龙语料…'});
  try {
    const corpora = await extendedApi.corpora();
    const corpus = corpora.find(item => item.corpus_id === 'seasons');
    if (!corpus) throw new Error('后端没有提供四季接龙语料。');
    const [prefix, full] = await Promise.all([api.tokenize(seasonPrompt, false, false), api.tokenize(corpus.text, false, false)]);
    const target = nextCorpusToken(prefix.tokens, full.tokens);
    if (run.modelId && !(await api.models()).some(model => model.model_id === run.modelId)) run = {};
    if (!run.modelId) {
      const model = await api.loadModel({preset: 'minimind-micro', seed: 42, name: '四季接龙 · 对比实验'});
      run.modelId = model.model_id;
    }
    const modelId = run.modelId;
    const capture = async (steps: number) => {
      const trace = await api.forward({model_id: modelId, text: seasonPrompt, add_bos: false,
        sampling: {do_sample: false, temperature: 1, repetition_penalty: 1}});
      if ((trace.training_steps != null && trace.training_steps !== steps) ||
        (trace.weight_origin && trace.weight_origin !== 'random')) {
        run = {};
        throw new Error('实验模型也被另一项训练更新过。请重新开始，用独立模型对齐训练步数。');
      }
      if (trace.tokens.length !== prefix.tokens.length || trace.tokens.some((t, i) => t.id !== prefix.tokens[i].id)) {
        throw new Error('两次运行的词元不同，无法逐格对照。');
      }
      return readObservation(trace, target);
    };
    store.setState({message: '正在读取训练前的向量、注意力和概率…'});
    run.before ??= await capture(0);
    // Re-read the session first on a retry: a lost HTTP response can still
    // correspond to a successful optimizer step on the server.
    let session = run.sessionId ? await extendedApi.getTrainingSession(run.sessionId) :
      await extendedApi.createTrainingSession({model_id: modelId, corpus_id: corpus.corpus_id,
        sample_prompt: seasonPrompt, total_steps: totalSteps, snapshot_interval: totalSteps,
        batch_size: 2, seq_len: 12, lr: 0.012});
    run.sessionId = session.session_id;
    while (session.steps.length < totalSteps && session.status === 'paused') {
      const completed = session.steps.length;
      store.setState({message: `正在训练四季接龙模型，已完成 ${completed} / ${totalSteps} 步…`});
      session = await extendedApi.stepTrainingSession(session.session_id, Math.min(10, totalSteps - completed));
      if (session.steps.length <= completed) throw new Error('训练没有推进，请检查会话后重试。');
    }
    if (session.steps.length !== totalSteps || session.status !== 'completed') throw new Error('实验会话未完成 100 步训练。');
    store.setState({message: '已完成 100 步，正在用相同输入再推理一次…'});
    const after = await capture(totalSteps);
    const before = run.before;
    if (before.width !== after.width || before.attention.length !== after.attention.length) throw new Error('训练前后的张量形状不一致。');
    store.setState({result: {modelId, corpus: corpus.text, target, before, after}, message: ''});
  } catch (reason) {
    store.setState({error: reason instanceof Error ? reason.message : String(reason)});
  } finally { store.setState({busy: false}); }
}
