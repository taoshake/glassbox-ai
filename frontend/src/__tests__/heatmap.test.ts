import {describe,expect,it} from 'vitest';
import {axisTicks,cellAt,colorIndex,colorTable,initialView,limitView,zoomAt} from '../components/webgl/heatmap';
import {tensorName, traceEntries} from '../components/inspector/tensorCatalog';
import type {OpRecord, TensorRef} from '../types/api';
import {formatScalar} from '../components/common/ScalarFormat';
describe('热力图坐标与色带',()=>{
  it('小矩阵边缘标签始终对准单元中央，放大与平移后只显示可见标签',()=>{
    expect(axisTicks(3,0,1,300,38).map(tick=>tick.position)).toEqual([50,150,250]);
    for(const tick of axisTicks(12,0.25,2,300,38)){
      expect(cellAt({left:0.25,top:0,zoom:2},tick.position/300,0.4,1,12)?.[1]).toBe(tick.index);
    }
  });
  it('鼠标锚点在缩放前后命中同一单元',()=>{const point=[0.731,0.217] as const,view=zoomAt(initialView,...point,12);expect(cellAt(view,...point,6400,768)).toEqual(cellAt(initialView,...point,6400,768));});
  it('限制平移与倍率，正确处理向量和边缘',()=>{const zoomed=zoomAt(initialView,1,1,900);expect(zoomed.zoom).toBe(80);expect(cellAt(zoomed,.999,.999,1,768)).toEqual([0,767]);expect(cellAt(initialView,1,0,5,3)).toBeNull();expect(limitView({zoom:2,left:2,top:-1})).toEqual({zoom:2,left:.5,top:0});expect(zoomAt(zoomed,0,0,.0001)).toEqual(initialView);});
  it('呈现负值、中点、正值及对数幅值',()=>{expect(colorIndex(0,[-2,2],'RdBu')).toBe(128);expect(colorIndex(-2,[-2,2],'RdBu')).toBe(0);expect(colorIndex(2,[-2,2],'RdBu')).toBe(255);expect(colorIndex(-1,[-10,10],'AbsLog')).toBe(colorIndex(1,[-10,10],'AbsLog'));expect(colorTable('Magma')).toHaveLength(1024);});
});
it('目录和手动对比沿用真实张量身份，显示一基层号与可读的差值来源',()=>{
  const owner='tr_8c717137d65a4b3faccfea914b0ef249';
  const before=owner+':input', after=owner+':op_002:out', delta=owner+':op_002:delta';
  const ref=(id:string,name:string):TensorRef=>({tensor_id:id,name,shape:[3,3],axis_names:['query_token','key_token'],role:'activation',dtype:'float32',stats:null});
  const difference=ref(delta,after+' − '+before);
  const tensors={[before]:ref(before,'x'),[after]:ref(after,'normalized'),[delta]:difference};
  const op: OpRecord={op_id:'op_002',op_index:2,op_type:'rmsnorm.pow2',category:'rmsnorm',display_name:'平方 (Square)',
    block:'input_layernorm',parent_group:'layer_0.input_layernorm',layer_idx:0,attributes:{},
    formula_latex:'x^2',zh_explain:'逐元素平方',source_ref:{file:'model_minimind.py',start_line:1,end_line:1},
    duration_ms:1,supports_provenance:false,
    inputs:[{slot:'x',tensor_id:before}],outputs:[{slot:'out',tensor_id:after}],params:[],
    delta:{comparable:true,input_tensor_id:before,output_tensor_id:after,delta_tensor_id:delta,top_changed:[],
      l2_diff:null,mean_abs_diff:null,max_abs_diff:null,cosine_similarity:null,norm_ratio:null}};
  const entries=traceEntries({ops:[op],tensors});
  const catalog=new Map(entries.map(entry=>[entry.id,entry]));
  expect(tensorName(difference,catalog)).toBe('第 1 层 · 输入归一化 · 平方 · 前后差值');
  expect(tensorName(ref('diff_123',after+' − '+before),catalog)).not.toContain(owner);
  expect(catalog.get(delta)?.technical).toContain(owner);
  expect(entries.every(entry=>!entry.name.includes(owner))).toBe(true);
});
describe('精确数值格式',()=>{it('原始字节与 JSON 标记使用同一种表示',()=>{for(const [value,special] of [[-Infinity,'-inf'],[Infinity,'+inf'],[NaN,'nan']] as const)expect(formatScalar(value)).toBe(formatScalar({value:null,special}));expect(formatScalar(null)).toBe('—');expect(formatScalar(.125,5)).toBe('0.12500');expect(formatScalar(1e-12)).toMatch(/e-12$/);});});
