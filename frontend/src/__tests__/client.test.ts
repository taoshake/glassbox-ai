import {afterEach,describe,expect,it,vi} from 'vitest';
import {api,fetchTensorSlice,parseBinarySlice,fetchPlane} from '../api/client';
function binary(id:string,values:number[],shape:string,headers:Record<string,string>={}){
  const buffer=new ArrayBuffer(values.length*4),view=new DataView(buffer);values.forEach((value,idx)=>view.setFloat32(idx*4,value,true));
  return new Response(buffer,{headers:{'X-Tensor-Id':id,'X-Tensor-Shape':shape,'X-Slice-Shape':shape,'X-Slice-Offsets':shape.split(',').map(()=>0).join(','),'X-Tensor-Dtype':'float32','X-Min-Finite':'','X-Max-Finite':'',...headers}});
}
afterEach(()=>vi.unstubAllGlobals());
describe('Phase 1 切片协议',()=>{
  it('模型目录的同一坐标在写回后重新读取当前权重',async()=>{
    const id='mdl_test:param:model.embed_tokens.weight';
    vi.stubGlobal('fetch',vi.fn()
      .mockResolvedValueOnce(binary(id,[0.5],'1'))
      .mockResolvedValueOnce(binary(id,[0.25],'1')));
    expect((await fetchTensorSlice(id)).data[0]).toBe(0.5);
    expect((await fetchTensorSlice(id)).data[0]).toBe(0.25);
  });
  it('读取小端字节、完整形状、切片偏移、有限值与特殊值',async()=>{const result=await parseBinarySlice(binary('tr:out',[0.125,-Infinity,Infinity,NaN],'2,2',{'X-Tensor-Shape':'4,8,32','X-Slice-Offsets':'3,7','X-Min-Finite':'0.125','X-Max-Finite':'0.125'}));expect(result).toMatchObject({tensorShape:[4,8,32],sliceShape:[2,2],offsets:[3,7],minFinite:0.125,maxFinite:0.125});expect([...result.data]).toEqual([0.125,-Infinity,Infinity,NaN]);});
  it('空有限值域不转成零，拒绝不完整的负载',async()=>{expect((await parseBinarySlice(binary('empty',[-Infinity],'1'))).minFinite).toBeNull();await expect(parseBinarySlice(binary('bad',[1],'2'))).rejects.toThrow('长度');await expect(parseBinarySlice(new Response())).rejects.toThrow('响应头');});
  it('对相同切片合并并发请求，缓存命中并保留最近访问的 64 项',async()=>{const fetcher=vi.fn(async(path:string)=>{const url=new URL(path,'http://localhost'),id=decodeURIComponent(url.pathname.split('/')[3]);return binary(id,[2],'1');});vi.stubGlobal('fetch',fetcher);const opts={fixed_axes:{head:3},downsample:2};await Promise.all([fetchTensorSlice('cache:0',opts),fetchTensorSlice('cache:0',opts)]);const url=new URL(fetcher.mock.calls[0][0],'http://localhost');expect(url.searchParams.get('fixed_axes')).toBe('{"head":3}');expect(url.searchParams.get('format')).toBe('binary');expect(url.searchParams.get('downsample')).toBe('2');for(let idx=1;idx<64;idx++)await fetchTensorSlice(`cache:${idx}`);await fetchTensorSlice('cache:0',opts);await fetchTensorSlice('cache:64');await fetchTensorSlice('cache:0',opts);expect(fetcher).toHaveBeenCalledTimes(65);await fetchTensorSlice('cache:1');expect(fetcher).toHaveBeenCalledTimes(66);});
  it('将超过后端单次上限的精确分块按行主序拼接',async()=>{const cols=1024,rows=2049;vi.stubGlobal('fetch',vi.fn(async(path:string)=>{const query=new URL(path,'http://localhost').searchParams,start=Number(query.get('row_start')),end=Number(query.get('row_end'));const values=new Float32Array((end-start)*cols);values[0]=start;return new Response(values.buffer,{headers:{'X-Tensor-Id':'large','X-Tensor-Dtype':'float32','X-Tensor-Shape':`${rows},${cols}`,'X-Slice-Shape':`${end-start},${cols}`,'X-Slice-Offsets':`${start},0`,'X-Min-Finite':'0','X-Max-Finite':String(start)}});}));const result=await fetchPlane('large',[rows,cols],[]);expect(result.length).toBe(rows*cols);expect(result[2048*cols]).toBe(2048);expect(fetch).toHaveBeenCalledTimes(2);});
  it('保留后端错误详情，严格按请求体发送差值张量 ID',async()=>{const fetcher=vi.fn().mockResolvedValue(new Response(JSON.stringify({detail:'张量不存在'}),{status:404}));vi.stubGlobal('fetch',fetcher);await expect(api.diff('甲','乙')).rejects.toThrow('张量不存在');expect(fetcher).toHaveBeenCalledWith('/api/tensors/diff',expect.objectContaining({method:'POST',body:'{"tensor_a_id":"甲","tensor_b_id":"乙"}'}));});
});
