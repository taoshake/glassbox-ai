import type { MathSource } from './spatialTypes';
import { replayFamily } from '../micro/replay/replayScenes';

/** A concise expression on the selected physical component. The full derivation
 * still uses the op type, real tensor bindings and chapter-specific formula. */
export function componentFormula(source:MathSource) {
  const part=source.part;
  if (!part)return;
  if ('training' in source) {
    switch(source.phase) {
      case 'update': return "w'=w+\\Delta w";
      case 'loss': return '\\ell=-\\ln p_y';
      case 'backward':
        if(part.kind==='loss')return 'g_y=(p_y-1)/N';
        if(part.kind==='embedding')return 'g_{E[i]}\\mathrel{+}=g_t';
        if(part.kind==='layer'||part.kind==='residual')return;
        return 'g_X\\gets g_Y';
      default:
        if(part.kind==='layer'||part.kind==='residual')return part.id.endsWith('/after-ffn')?"H'=R+F":'R=H+Y';
        if(part.kind==='embedding')return 'x_t=E[i_t]';
        return 'Y=f(X)';
    }
  }
  if(part.kind==='layer' && (!source.op||source.op.op_id===part.opIds[0]))return 'R=H+Y';
  const type=source.op?.op_type;
  if(!type)return;
  switch(type) {
    case 'embed_lookup':return 'x_t=E[i_t]';
    case 'attn.qk_matmul':return 'S=QK^\\top';
    case 'attn.pv_matmul':return 'O=PV';
    case 'attn.qk_scale':return 's=S/\\sqrt{D_h}';
    case 'attn.causal_mask':return 'm_{j>i}=-\\infty';
    case 'attn.softmax_max':return 'r_i=\\max_j m_{ij}';
    case 'attn.softmax_exp':return 'e^{m_{ij}-r_i}';
    case 'attn.softmax_prob':return 'P=\\operatorname{softmax}(m)';
    case 'attn.concat_heads':return 'c=hD_h+d';
    case 'attn.gqa_repeat_k':case 'attn.gqa_repeat_v':return 'h=\\lfloor q/r\\rfloor';
    case 'attn.rope_q':case 'attn.rope_k':case 'attn.rope_freqs':return '\\alpha=t\\,\\omega_d';
    case 'residual.add_attn':return 'R=H+Y';
    case 'residual.add_mlp':return "H'=R+F";
    case 'moe.router_softmax':return 'p=\\operatorname{softmax}(L)';
    case 'moe.topk_select':return 'I=\\operatorname{TopK}(p)';
    case 'moe.weighted_combine':return 'Y=\\sum_e w_eF_e';
  }
  if(type.startsWith('rmsnorm.')||type.endsWith('_norm'))return 'y=\\operatorname{RMSNorm}(x)';
  if(type.startsWith('sampling.'))return "p'=\\operatorname{softmax}(s')";
  if(type.endsWith('.sigmoid'))return 's=\\sigma(G)';
  if(type.endsWith('.silu'))return 'A=G\\odot s';
  if(type.endsWith('.swiglu_mul'))return 'Y=A\\odot U';
  if(replayFamily(type)==='projection')return 'y=Wx';
}
