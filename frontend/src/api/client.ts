import type { BinarySliceResult, DeltaSummary, FormattedScalar, ForwardRequest, HealthInfo, JsonNumber, LoadRequest, ModelPreset, ModelSummary, ParameterInfo, ProvenanceRequest, ProvenanceResult, SliceOptions, SourceRef, SourceResponse, TensorRef, TokenizeResult, TraceSummary, TrajectoryResult } from '../types/api';

const segment = encodeURIComponent;
function query(values:object) {
  const params = new URLSearchParams();
  for (const [key,value] of Object.entries(values).sort(([left],[right])=>left.localeCompare(right))) {
    if (value !== undefined) params.set(key, typeof value === 'object' ? JSON.stringify(value) : String(value));
  }
  return params.toString();
}
async function request(path:string, body?:unknown) {
  let response:Response;
  try { response = await fetch(`/api${path}`, body === undefined ? undefined : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)}); }
  catch { throw new Error('无法连接后端，请检查服务是否已启动。'); }
  if (!response.ok) {
    const detail = (await response.json().catch(()=>null))?.detail;
    throw new Error(typeof detail === 'string' ? detail : `请求失败（HTTP ${response.status}）`);
  }
  return response;
}
async function json<Result>(path:string, body?:unknown):Promise<Result> { return (await request(path, body)).json(); }
const tensor = (id:string)=>`/tensors/${segment(id)}`;
export const api = {
  health:()=>json<HealthInfo>('/health'), presets:()=>json<ModelPreset[]>('/models/presets'), models:()=>json<ModelSummary[]>('/models'),
  loadModel:(body:LoadRequest)=>json<ModelSummary>('/models/load',body), parameters:(id:string)=>json<ParameterInfo[]>(`/models/${segment(id)}/parameters`),
  tokenize:(text:string,add_bos=false,trace_merges=true)=>json<TokenizeResult>('/tokenize',{text,add_bos,trace_merges}),
  forward:(body:ForwardRequest)=>json<TraceSummary>('/traces/forward',body), trace:(id:string)=>json<TraceSummary>(`/traces/${segment(id)}`),
  trajectory:(id:string,token_idx=0,dims=[0,1,2,3],stage:TrajectoryResult['stage']='residual')=>json<TrajectoryResult>(`/traces/${segment(id)}/trajectory?${query({token_idx,dims:dims.join(','),stage})}`),
  provenance:(id:string,op:string,body:ProvenanceRequest)=>json<ProvenanceResult>(`/traces/${segment(id)}/ops/${segment(op)}/provenance`,body),
  meta:(id:string)=>json<TensorRef>(`${tensor(id)}/meta`), value:(id:string,coord:number[])=>json<FormattedScalar & {tensor_id:string;coord:number[]}>(`${tensor(id)}/value?${query({coord:coord.join(',')})}`),
  diff:(tensor_a_id:string,tensor_b_id:string)=>json<DeltaSummary>('/tensors/diff',{tensor_a_id,tensor_b_id}),
  source:(options:Partial<SourceRef>={})=>json<SourceResponse>(`/source?${query(options)}`),
  sliceJson:(id:string,opts:SliceOptions={})=>json<{tensor_id:string;shape:number[];offsets:number[];values:JsonNumber[]|JsonNumber[][]}>(`${tensor(id)}/slice?${query({...opts,format:'json'})}`),
};
export async function parseBinarySlice(response:Response):Promise<BinarySliceResult> {
  const header = (key:string)=>{ const value=response.headers.get(key); if(value===null) throw new Error(`切片缺少响应头：${key}`); return value; };
  const shape = (key:string)=>{ const raw=header(key); if(!/^\d+(,\d+)*$/.test(raw)) throw new Error('切片坐标或形状无效'); return raw.split(',').map(Number); };
  const finite = (key:string)=>{ const raw=header(key); if(raw==='') return null; const value=Number(raw); if(!Number.isFinite(value)) throw new Error('切片值域无效'); return value; };
  const sliceShape=shape('X-Slice-Shape'), offsets=shape('X-Slice-Offsets'), buffer=await response.arrayBuffer();
  if(header('X-Tensor-Dtype')!=='float32' || ![1,2].includes(sliceShape.length) || offsets.length!==sliceShape.length || buffer.byteLength!==4*sliceShape.reduce((size,dim)=>size*dim,1)) throw new Error('切片类型、形状与字节长度不符');
  const data=new Float32Array(buffer);
  if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1) { const view=new DataView(buffer); for(let idx=0;idx<data.length;idx++) data[idx]=view.getFloat32(idx*4,true); }
  return {tensorId:header('X-Tensor-Id'), tensorShape:shape('X-Tensor-Shape'), sliceShape, offsets, minFinite:finite('X-Min-Finite'), maxFinite:finite('X-Max-Finite'), data};
}
const cache=new Map<string,BinarySliceResult>(), pending=new Map<string,Promise<BinarySliceResult>>();
let cachedBytes=0;
export async function fetchTensorSlice(id:string,opts:SliceOptions={}):Promise<BinarySliceResult> {
  const key=`${tensor(id)}/slice?${query({...opts,format:'binary'})}`;
  async function read() {
    const result = await parseBinarySlice(await request(key));
    if (result.tensorId !== id) throw new Error('切片标识不匹配');
    return result;
  }
  // Even an in-flight request may precede an update of the current model.
  if (id.startsWith('mdl_') && id.includes(':param:')) return read();
  const hit=cache.get(key);
  if(hit) { cache.delete(key); cache.set(key,hit); return hit; }
  const active=pending.get(key); if(active) return active;
  const task=read().then(result=>{
    cache.set(key,result); cachedBytes+=result.data.byteLength;
    while(cache.size>64 || cachedBytes>64*1024*1024) { const oldest=cache.keys().next().value!; cachedBytes-=cache.get(oldest)!.data.byteLength; cache.delete(oldest); }
    return result;
  }).finally(()=>pending.delete(key));
  pending.set(key,task); return task;
}
export async function fetchPlane(id:string, shape:number[], fixed:number[], step=1, signal?:AbortSignal) {
  const vector=shape.length===1, rows=vector?1:Math.ceil(shape.at(-2)!/step), cols=Math.ceil(shape.at(-1)!/step);
  const opts={fixed_axes:fixed,downsample:step}, limit=2_097_152;
  if(rows*cols<=limit) return (await fetchTensorSlice(id,opts)).data;
  const data=new Float32Array(rows*cols), width=Math.min(cols,limit), height=Math.max(1,Math.floor(limit/width));
  for(let row=0;row<rows;row+=height) for(let col=0;col<cols;col+=width) {
    signal?.throwIfAborted();
    const bounds=vector?{}:{row_start:row*step,row_end:Math.min(shape.at(-2)!, (row+height)*step)};
    const tile=await fetchTensorSlice(id,{...opts,...bounds,col_start:col*step,col_end:Math.min(shape.at(-1)!, (col+width)*step)});
    const tileWidth=tile.sliceShape.at(-1)!;
    for(let offset=0;offset<tile.data.length;offset+=tileWidth) data.set(tile.data.subarray(offset,offset+tileWidth),(row+offset/tileWidth)*cols+col);
  }
  return data;
}
