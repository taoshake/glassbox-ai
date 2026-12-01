import type {
  ActivationPatchingResult,
  AdamWCellResult,
  BackwardRequest,
  BackwardTraceSummary,
  CorpusInfo,
  DLAResult,
  EmbeddingNeighborsResult,
  LogitLensResult,
  ParamSpectrum,
  ParamUsageResult,
  PrecisionCompareResult,
  SurgeryRequest,
  SurgeryResult,
  TrainingSessionRequest,
  TrainingSessionSummary,
  TrainingSnapshot,
} from '../types/extended';

const seg = encodeURIComponent;

function encodePath(path: string): string {
  return path.split('/').map(seg).join('/');
}

async function reqJson<T>(path: string, body?: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(
      `/api${path}`,
      body === undefined
        ? undefined
        : {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          },
    );
  } catch {
    throw new Error('无法连接后端，请检查服务是否已启动。');
  }
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail;
    throw new Error(typeof detail === 'string' ? detail : `请求失败（HTTP ${response.status}）`);
  }
  return response.json();
}

export const extendedApi = {
  // Phase 4: Parameter Atlas & Live Surgery
  paramSvd: (modelId: string, paramName: string, maxRank = 64) =>
    reqJson<ParamSpectrum>(`/models/${seg(modelId)}/parameters/${encodePath(paramName)}/svd?max_rank=${maxRank}`),

  embeddingNeighbors: (modelId: string, opts: { token_id?: number; text?: string; top_k?: number }) => {
    const params = new URLSearchParams();
    if (opts.token_id !== undefined) params.set('token_id', String(opts.token_id));
    if (opts.text !== undefined) params.set('text', opts.text);
    if (opts.top_k !== undefined) params.set('top_k', String(opts.top_k));
    return reqJson<EmbeddingNeighborsResult>(`/models/${seg(modelId)}/embeddings/neighbors?${params.toString()}`);
  },

  paramUsage: (traceId: string, paramName: string) =>
    reqJson<ParamUsageResult>(`/traces/${seg(traceId)}/param-usage/${encodePath(paramName)}`),

  runSurgery: (body: SurgeryRequest) => reqJson<SurgeryResult>('/surgery/run', body),

  // Phase 6: Backprop, AdamW & Live GPU Training
  runBackward: (body: BackwardRequest) => reqJson<BackwardTraceSummary>('/traces/backward', body),

  adamwCell: (backwardId: string, paramName: string, coord: number[]) =>
    reqJson<AdamWCellResult>(`/traces/backward/${seg(backwardId)}/adamw-cell`, {
      param_name: paramName,
      coord,
    }),

  corpora: () => reqJson<CorpusInfo[]>('/training/corpora'),

  createTrainingSession: (body: TrainingSessionRequest) =>
    reqJson<TrainingSessionSummary>('/training/sessions', body),

  getTrainingSession: (sessionId: string) =>
    reqJson<TrainingSessionSummary>(`/training/sessions/${seg(sessionId)}`),

  stepTrainingSession: (sessionId: string, n = 1) =>
    reqJson<TrainingSessionSummary>(`/training/sessions/${seg(sessionId)}/step`, { n }),

  controlTrainingSession: (sessionId: string, action: 'start' | 'pause' | 'stop') =>
    reqJson<TrainingSessionSummary>(`/training/sessions/${seg(sessionId)}/control`, { action }),

  getTrainingSnapshot: (sessionId: string, step: number) =>
    reqJson<TrainingSnapshot>(`/training/sessions/${seg(sessionId)}/snapshots/${step}`),

  trainWsUrl: (sessionId: string) => {
    const proto = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = typeof window !== 'undefined' ? window.location.host : '127.0.0.1:5173';
    return `${proto}//${host}/api/ws/train/${seg(sessionId)}`;
  },

  // Phase 7: Mechanistic Interpretability & Precision
  logitLens: (body: { model_id: string; text: string; add_bos?: boolean; top_k?: number; include_sublayers?: boolean }) =>
    reqJson<LogitLensResult>('/interp/logit-lens', body),

  dla: (body: { model_id: string; text: string; add_bos?: boolean; token_idx?: number; target_token_id?: number | null }) =>
    reqJson<DLAResult>('/interp/dla', body),

  activationPatching: (body: {
    model_id: string;
    clean_text: string;
    corrupted_text: string;
    target_token_id?: number | null;
    metric?: 'logit_diff' | 'logit';
    granularity?: 'head_and_mlp';
    add_bos?: boolean;
  }) => reqJson<ActivationPatchingResult>('/interp/activation-patching', body),

  precisionCompare: (body: { model_id: string; text: string; add_bos?: boolean; precisions?: ('fp16' | 'bf16' | 'int8')[] }) =>
    reqJson<PrecisionCompareResult>('/interp/precision-compare', body),
};
