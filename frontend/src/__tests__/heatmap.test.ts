import {describe,expect,it} from 'vitest';
import {cellAt,colorIndex,colorTable,initialView,limitView,zoomAt} from '../components/webgl/heatmap';
import {formatScalar} from '../components/common/ScalarFormat';
describe('热力图坐标与色带',()=>{
  it('鼠标锚点在缩放前后命中同一单元',()=>{const point=[0.731,0.217] as const,view=zoomAt(initialView,...point,12);expect(cellAt(view,...point,6400,768)).toEqual(cellAt(initialView,...point,6400,768));});
  it('限制平移与倍率，正确处理向量和边缘',()=>{const zoomed=zoomAt(initialView,1,1,900);expect(zoomed.zoom).toBe(80);expect(cellAt(zoomed,.999,.999,1,768)).toEqual([0,767]);expect(cellAt(initialView,1,0,5,3)).toBeNull();expect(limitView({zoom:2,left:2,top:-1})).toEqual({zoom:2,left:.5,top:0});expect(zoomAt(zoomed,0,0,.0001)).toEqual(initialView);});
  it('呈现负值、中点、正值及对数幅值',()=>{expect(colorIndex(0,[-2,2],'RdBu')).toBe(128);expect(colorIndex(-2,[-2,2],'RdBu')).toBe(0);expect(colorIndex(2,[-2,2],'RdBu')).toBe(255);expect(colorIndex(-1,[-10,10],'AbsLog')).toBe(colorIndex(1,[-10,10],'AbsLog'));expect(colorTable('Magma')).toHaveLength(1024);});
});
describe('精确数值格式',()=>{it('原始字节与 JSON 标记使用同一种表示',()=>{for(const [value,special] of [[-Infinity,'-inf'],[Infinity,'+inf'],[NaN,'nan']] as const)expect(formatScalar(value)).toBe(formatScalar({value:null,special}));expect(formatScalar(null)).toBe('—');expect(formatScalar(.125,5)).toBe('0.12500');expect(formatScalar(1e-12)).toMatch(/e-12$/);});});
