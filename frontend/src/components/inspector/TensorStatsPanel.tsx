import { useEffect,useRef } from 'react';
import { init,use } from 'echarts/core';
import { BarChart } from 'echarts/charts';
import { GridComponent,TooltipComponent } from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { TensorRef,Histogram } from '../../types/api';
import { axisLabel } from '../micro/vectorSlice';
import { KatexFormula } from '../common/KatexFormula';
import { formatScalar } from '../common/ScalarFormat';
use([BarChart,GridComponent,TooltipComponent,CanvasRenderer]);
function Distribution({hist}:{hist:Histogram}){
  const host=useRef<HTMLDivElement>(null);
  useEffect(()=>{if(!host.current||!hist.counts.length)return;const chart=init(host.current);const labels=hist.counts.map((_,idx)=>`${hist.bin_edges[idx]} 至 ${hist.bin_edges[idx+1]}`);
    chart.setOption({animation:false,tooltip:{trigger:'axis',confine:true},grid:{left:38,right:8,top:10,bottom:20},xAxis:{type:'category',data:labels,axisLabel:{show:false}},yAxis:{type:'value',minInterval:1},series:[{name:'元素数',type:'bar',barCategoryGap:'0%',data:hist.counts,itemStyle:{color:'#7262c4'}}]});const observer=typeof ResizeObserver==='undefined'?null:new ResizeObserver(()=>chart.resize());observer?.observe(host.current);return()=>{observer?.disconnect();chart.dispose();};},[hist]);
  return <div className="histogram" ref={host} aria-label={`${hist.counts.length} 桶有限值直方图`}/>;
}
export function TensorStatsPanel({tensor,onSelect}:{tensor:TensorRef;onSelect:(coord:number[])=>void}){
  const stats=tensor.stats;if(!stats)return <p>此张量暂无统计。</p>;
  const fields={最小值:stats.min,最大值:stats.max,均值:stats.mean,标准差:stats.std,'L1 范数':stats.l1_norm,'L2 范数':stats.l2_norm,绝对峰值:stats.abs_max,零值比例:stats.zero_ratio,...stats.quantiles};
  return <section className="panel"><h3>全张量统计 <small>Statistics</small></h3><p>{tensor.shape.join(' × ')} · {tensor.axis_names.map(axisLabel).join(' / ')}</p>
    <details><summary>怎样读统计量？</summary>
      <p>这里统计整张量，缩放和取样只改变左图。均值、分位数、范数与零值比例只用有限值。p50 表示中位数。</p>
      <KatexFormula latex={String.raw`\|x\|_1=\sum_i |x_i|`}/>
      <KatexFormula latex={String.raw`\|x\|_2=\sqrt{\sum_i x_i^2}`}/>
      <p>L1 把绝对值相加，L2 先平方再求和、开方。比较相同形状的张量时，较大的分量对 L2 的影响更明显。</p>
    </details>
    <dl>{Object.entries({元素数:stats.numel,有限值:stats.finite_count,'−∞':stats.neg_inf_count,'+∞':stats.pos_inf_count,NaN:stats.nan_count,...Object.fromEntries(Object.entries(fields).map(([name,value])=>[name,formatScalar(value)]))}).map(([name,value])=><div key={name}><dt>{name}</dt><dd>{value}</dd></div>)}</dl><h4>有限值分布 · {stats.histogram.counts.length} 桶</h4><Distribution hist={stats.histogram}/>{([['正极值',stats.top_pos],['负极值',stats.top_neg]] as const).map(([name,items])=><details key={name} open><summary>{name} · Top {items.length}</summary>{items.map(item=><button className="extreme" key={item.index.join()} onClick={()=>onSelect(item.index)}><span>[{item.index.join(', ')}]</span>{formatScalar(item.value)}</button>)}</details>)}</section>;
}
