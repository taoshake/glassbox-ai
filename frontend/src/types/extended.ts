import type { DeltaSummary, ForwardRequest, JsonNumber, TensorRef, TensorStats, Token } from './api';

export interface NormCurve {
  min: number;
  max: number;
  mean: number;
  std: number;
  values: number[];
}

export interface ParamSpectrum1D {
  param_name: string;
  shape: number[];
  is_1d: true;
  stats: TensorStats;
  values_preview: JsonNumber[];
}

export interface ParamSpectrum2D {
  param_name: string;
  shape: number[];
  is_1d: false;
  rank_total: number;
  singular_values: number[];
  cumulative_energy: number[];
  effective_rank: number;
  spectral_norm: number;
  frobenius_norm: number;
  condition_number: number;
  row_norms: NormCurve;
  col_norms: NormCurve;
}

export type ParamSpectrum = ParamSpectrum1D | ParamSpectrum2D;

export interface EmbeddingNeighborItem {
  token_id: number;
  token: string | null;
  display: string;
  cosine_similarity: number;
  l2_distance: number;
  norm: number;
}

export interface EmbeddingNeighborsResult {
  token_id: number;
  neighbors: EmbeddingNeighborItem[];
  farthest: EmbeddingNeighborItem[];
}

export interface ParamUsageOp {
  op_id: string;
  op_index: number;
  op_type: string;
  display_name: string;
  layer_idx: number | null;
  block: string;
  output_tensor_id: string;
}

export interface ParamUsageResult {
  trace_id: string;
  param_name: string;
  ops: ParamUsageOp[];
}

export type EditMode = 'set' | 'add' | 'scale';

export interface WeightEdit {
  param_name: string;
  coord: number[];
  mode: EditMode;
  value: number;
}

export interface ActivationEdit {
  op_type: string;
  layer_idx: number | null;
  coord: number[] | null;
  mode: EditMode;
  value: number;
}

export interface AblationSpec {
  kind: 'head' | 'attn' | 'mlp' | 'layer' | 'expert';
  layer_idx: number;
  head_idx?: number | null;
  expert_idx?: number | null;
}

export interface SurgeryRequest extends ForwardRequest {
  baseline_trace_id?: string | null;
  weight_edits: WeightEdit[];
  activation_edits: ActivationEdit[];
  ablations: AblationSpec[];
}

export interface CheckpointDelta extends DeltaSummary {
  op_type: string;
  layer_idx: number | null;
  block: string;
}

export interface TokenDiffEntry {
  token_id: number;
  display: string;
  baseline_prob: number;
  edited_prob: number;
  prob_delta: number;
  baseline_logit: number;
  edited_logit: number;
  logit_delta: number;
}

export interface LogitDelta extends DeltaSummary {
  top_increases: TokenDiffEntry[];
  top_decreases: TokenDiffEntry[];
}

export interface TopTokenCandidate {
  id?: number;
  token_id?: number;
  display: string;
  prob: number;
  logit: number;
}

export interface SurgeryResult {
  baseline_trace_id: string;
  edited_trace_id: string;
  applied_edits_summary: Record<string, number>;
  layer_diffs: CheckpointDelta[];
  logit_diff: LogitDelta;
  baseline_top_tokens: TopTokenCandidate[];
  edited_top_tokens: TopTokenCandidate[];
}

// --- Phase 6: Backprop, AdamW & Live GPU Training ---

export interface BackwardRequest {
  model_id: string;
  text: string;
  add_bos?: boolean;
  lr?: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
  weight_decay?: number;
  step_num?: number;
  grad_clip?: number;
  apply_update?: boolean;
}

export interface ParamGradSummary {
  param_name: string;
  grad_tensor_id: string;
  grad_l2_norm: number;
  grad_max_abs: number;
}

export interface BackwardOpRecord {
  op_index: number;
  op_id: string;
  name: string;
  layer_idx: number | null;
  block: string;
  formula_latex: string;
  zh_explain: string;
  forward_input_tensor_id?: string;
  forward_output_tensor_id?: string;
  grad_output_tensor_id: string;
  grad_input_tensor_id: string | null;
  param_grads: ParamGradSummary[];
}

export interface AdamWParamSummary {
  param_name: string;
  shape: number[];
  w_old_tensor_id: string;
  grad_tensor_id: string;
  m_tensor_id: string;
  v_tensor_id: string;
  delta_w_tensor_id: string;
  w_new_tensor_id: string;
  grad_norm: number;
  update_norm: number;
  update_to_weight_ratio: number | null;
}

export interface PerTokenLoss {
  target_token: Token;
  target_prob: number;
  nll_loss: number;
}

export interface BackwardTraceSummary {
  backward_id: string;
  model_id: string;
  text: string;
  tokens: Token[];
  ce_loss: number;
  aux_loss: number;
  total_loss: number;
  per_token_loss: PerTokenLoss[];
  grad_global_norm_before_clip: number;
  grad_global_norm_after_clip: number;
  clip_coef: number;
  backward_ops: BackwardOpRecord[];
  adamw_params: AdamWParamSummary[];
  tensors: Record<string, TensorRef>;
}

export interface AdamWCellResult {
  w_old: number;
  grad: number;
  m: number;
  v: number;
  m_hat: number;
  v_hat: number;
  weight_decay_term: number;
  adam_step_term: number;
  delta_w: number;
  w_new: number;
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  weight_decay: number;
  step_num: number;
  verification_error: number;
  formula_substituted: string;
}

export interface CorpusInfo {
  corpus_id: string;
  name: string;
  text: string;
}

export interface TrainingSessionRequest {
  model_id?: string | null;
  preset?: 'minimind-micro' | 'minimind-lab';
  device?: string;
  corpus_id?: string;
  custom_text?: string | null;
  lr?: number;
  weight_decay?: number;
  grad_clip?: number;
  batch_size?: number;
  seq_len?: number;
  total_steps?: number;
  snapshot_interval?: number;
  sample_prompt?: string;
  snapshot_layer?: number;
}

export interface TrainingStepMetric {
  step: number;
  loss: number;
  lr: number;
  grad_norm: number;
  tokens_per_sec: number;
  sample_text: string;
  snapshot_saved: boolean;
}

export interface TrainingSnapshot {
  step: number;
  snapshot_id: string;
  layer_idx: number;
  tensors: Record<string, TensorRef>;
}

export interface TrainingSessionSummary {
  session_id: string;
  model_id: string;
  device: string;
  status: 'paused' | 'running' | 'completed' | 'stopped' | 'failed';
  error: string | null;
  config: Record<string, unknown>;
  latest: TrainingStepMetric | null;
  snapshots: TrainingSnapshot[];
  steps: number[];
  losses: number[];
  lrs: number[];
  grad_norms: number[];
  samples: string[];
}

// --- Phase 7: Mechanistic Interpretability & Precision ---

export interface LogitLensCandidate {
  id: number;
  display: string;
  prob: number;
  logit: number;
}

export interface LogitLensCell {
  top_tokens: LogitLensCandidate[];
  entropy: number;
  final_top1_prob: number;
}

export interface LogitLensResult {
  tokens: Token[];
  stages: string[];
  grid: LogitLensCell[][];
}

export interface DLAComponent {
  name: string;
  layer_idx: number | null;
  head_idx: number | null;
  contribution: number;
}

export interface DLAResult {
  tokens: Token[];
  target_token: { id: number; display: string; token?: string | null };
  actual_logit: number;
  components: DLAComponent[];
  sum_of_components: number;
  reconstruction_error: number;
}

export interface ActivationPatchingResult {
  clean_tokens: Token[];
  corrupted_tokens: Token[];
  target_token: { id: number; display: string; token?: string | null };
  contrast_token_id: number;
  contrast_token?: { id: number; display: string; token?: string | null };
  metric: 'logit_diff' | 'logit';
  baseline_clean_score: number;
  baseline_corrupted_score: number;
  head_effects: number[][];
  mlp_effects: number[];
  residual_effects: number[][];
}

export interface PrecisionErrorMetrics {
  l2_error: number;
  max_abs_error: number;
  cosine_similarity: number;
  snr_db: number | null;
  snr_special: '+inf' | '-inf' | 'nan' | null;
}

export interface PrecisionLayerError extends PrecisionErrorMetrics {
  layer_idx: number;
}

export interface PrecisionModeResult {
  layers: PrecisionLayerError[];
  logits: PrecisionErrorMetrics;
  kl_divergence: number;
  top1_match: boolean;
  top10: LogitLensCandidate[];
}

export interface PrecisionCompareResult {
  tokens: Token[];
  baseline: string;
  baseline_top10: LogitLensCandidate[];
  results: Record<string, PrecisionModeResult>;
}
