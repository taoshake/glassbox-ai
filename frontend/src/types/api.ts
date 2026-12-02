export type Special = '-inf' | '+inf' | 'nan';
type Nullable = number | null;
export interface FormattedScalar { value: Nullable; special: Special | null }
export type JsonNumber = number | FormattedScalar;
export interface IndexedValue { index: number[]; value: number }
export interface Histogram { bin_edges: number[]; counts: number[] }
export interface TensorStats {
  numel: number; finite_count: number; neg_inf_count: number; pos_inf_count: number; nan_count: number;
  min: Nullable; max: Nullable; mean: Nullable; std: Nullable; l1_norm: Nullable; l2_norm: Nullable;
  abs_max: Nullable; zero_ratio: Nullable; quantiles: Record<string, Nullable>; histogram: Histogram;
  top_pos: IndexedValue[]; top_neg: IndexedValue[];
}
export interface TensorRef {
  tensor_id: string; name: string; role: 'input'|'activation'|'parameter'|'buffer'|'mask'|'logits'|'probs'|'gradient';
  shape: number[]; axis_names: string[]; dtype: 'float32'; stats: TensorStats | null;
}
export interface DeltaSummary {
  comparable: boolean; input_tensor_id: string|null; output_tensor_id: string|null; delta_tensor_id: string|null;
  l2_diff: Nullable; mean_abs_diff: Nullable; max_abs_diff: Nullable; cosine_similarity: Nullable; norm_ratio: Nullable;
  top_changed: {index:number[]; before:number; after:number; delta:number}[]|null;
}
export interface HealthInfo {
  status:'ok'; version:string; python_version:string; torch_version:string; cuda_available:boolean;
  gpu_name:string|null; vram_total_mb:number; active_models:number; cached_traces:number;
}
interface ModelCounts { config:Record<string,unknown>; total_params:number; active_params:number; param_count_breakdown:Record<string,number> }
export interface ModelPreset extends ModelCounts { preset:string; recommended_use:string }
export interface WeightState { weight_origin?: 'random'|'checkpoint'|null; training_steps?: number|null; trained_corpus?: string|null }
export interface ModelSummary extends ModelCounts, WeightState { model_id:string; name:string; device:string }
export interface LoadRequest { preset?:string; config_overrides?:Record<string,unknown>; seed?:number; device?:string; checkpoint_path?:string|null; name?:string|null }
export interface ParameterInfo extends TensorRef { param_name:string; role:'parameter'; numel:number; layer_idx:number|null; module_group:string; tied_to:string|null }
export interface Sampling { temperature:number; top_k:number; top_p:number; repetition_penalty:number; do_sample:boolean; seed:number }
export interface Token { id:number; token:string; display:string; utf8_bytes:number[]; byte_length:number }
export interface TokenizeResult { tokens:Token[]; merges:{piece_index:number;rank:number;start_byte:number;end_byte:number;left:string;right:string;result:string;result_id:number}[]; pieces?:{symbols:string[];start_byte:number}[]; final_ids?:number[] }
export interface Slot { slot:string; tensor_id:string; source_tensor_id?:string }
export interface SourceRef { file:string; start_line:number; end_line:number }
export interface SourceResponse extends SourceRef { lines:{line:number;text:string}[] }
export interface OpRecord {
  op_index:number; op_id:string; op_type:string; display_name:string; category:string; layer_idx:number|null; block:string; parent_group:string;
  formula_latex:string; zh_explain:string; source_ref:SourceRef; inputs:Slot[]; params:(Slot & {param_name:string})[]; outputs:Slot[];
  attributes:Record<string,unknown>; delta:DeltaSummary; supports_provenance:boolean; duration_ms:number;
}
export type CandidateToken = (Token | {id:number;token:null;display:string;utf8_bytes:null;byte_length:null;in_tokenizer_vocab:false}) & {prob:number};
export type NextToken = CandidateToken & {sampled_token_id:number;sampled_token_text:string;sampled_prob:number;top_candidates:CandidateToken[]};
export interface TraceSummary extends WeightState { trace_id:string; model_id:string; text:string; tokens:Token[]; total_ops:number; ops:OpRecord[]; tensors:Record<string,TensorRef>; next_token:NextToken; timing_ms:number; surgery_edited?:boolean }
export interface ForwardRequest { model_id:string; text:string; add_bos?:boolean; sampling?:Partial<Sampling> }
export interface ProvenanceRequest { output_coord:number[]; top_k_contributors?:number; output_slot?:string|null }
export interface CellResult { output_coord:number[]; output_slot:string; output_value:Nullable; special:Special|null; formula_substituted:string; reconstructed_sum:Nullable; numerical_error:Nullable; [key:`${string}_special`]:Special|undefined }
type Product = {k:number; a:Nullable; b:Nullable; product:Nullable};
export interface MatmulResult extends CellResult { kind:'matmul'; k_len:number; a_label:string; b_label:string; a_values:JsonNumber[]; b_values:JsonNumber[]; products:JsonNumber[]; cumsum:JsonNumber[]; top_positive:Product[]; top_negative:Product[] }
export interface RMSNormResult extends CellResult { kind:'rmsnorm'; token_idx:number; dim_idx:number; x_val:Nullable; x_sq:Nullable; mean_sq:Nullable; eps:number; rms:Nullable; rsqrt:Nullable; x_norm:Nullable; gamma:Nullable; y_val:Nullable; all_x_sq_top_contributors:{dim_idx:number;x_sq:Nullable}[] }
export interface RoPEResult extends CellResult { kind:'rope'; head_idx:number; token_idx:number; pair_idx:number; dim_a:number; dim_b:number; x_a:Nullable; x_b:Nullable; theta:Nullable; angle:Nullable; cos:Nullable; sin:Nullable; out_a:Nullable; out_b:Nullable }
export interface SoftmaxResult extends CellResult { kind:'softmax'; row_coord:number[]; col_idx:number; raw_score:Nullable; row_max:Nullable; shifted:Nullable; exp_val:Nullable; sum_exp:Nullable; prob:Nullable; row_top_entries:{col_idx:number;score:Nullable;prob:Nullable}[] }
export interface ElementwiseResult extends CellResult { kind:'elementwise'; coord:number[]; lhs_value:Nullable; rhs_value:Nullable; scalar_const:Nullable }
export interface LookupResult extends CellResult { kind:'lookup'; token_idx:number; token_id:number; token_text:string; dim_idx:number; weight_row_index:number }
export interface MoERouteResult extends CellResult { kind:'moe_route'; token_idx:number; dim_idx:number; expert_logits:JsonNumber[]; expert_probs:JsonNumber[]; selected_experts:number[]; selected_weights:JsonNumber[]; expert_outputs_at_dim:JsonNumber[]; combined_value:Nullable }
export type ProvenanceResult = MatmulResult|RMSNormResult|RoPEResult|SoftmaxResult|ElementwiseResult|LookupResult|MoERouteResult;
export interface TrajectoryResult { trace_id:string; token_idx:number; dims:number[]; stage:'residual'|'all_hidden'; points:{op_id:string;op_type:string;layer_idx:number|null;tensor_id:string;row_index:number;values:JsonNumber[];l2_norm:JsonNumber;l2_change:JsonNumber|null}[] }
export interface SliceOptions { fixed_axes?:Record<string,number>|number[]; row_start?:number; row_end?:number; col_start?:number; col_end?:number; downsample?:number }
export interface BinarySliceResult { tensorId:string; tensorShape:number[]; sliceShape:number[]; offsets:number[]; minFinite:Nullable; maxFinite:Nullable; data:Float32Array }
