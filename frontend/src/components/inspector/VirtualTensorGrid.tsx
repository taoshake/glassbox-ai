import { useEffect,useMemo,useRef,useState } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import type { MatrixProps } from '../webgl/MatrixHeatmapGL';
import { formatScalar } from '../common/ScalarFormat';
import { useAppStore } from '../../store/useAppStore';
export function VirtualTensorGrid({data,rows,cols,selected,rowLabels,colLabels,onCellClick,step=1}:MatrixProps & {step?:number}){
  const scroll=useRef<HTMLDivElement>(null),[digits,setDigits]=useState('5'),[order,setOrder]=useState('原序'),[sortRow,setSortRow]=useState(0),[search,setSearch]=useState('');
  const pinned=useAppStore(state=>state.pinnedDims),toggle=useAppStore(state=>state.togglePin);
  const originRow = Math.min(rows-1,Math.floor(sortRow/step))*step;
  const [rowIds,colIds]=useMemo(()=>{
    let rs=Array.from({length:rows},(_,idx)=>idx),cs=Array.from({length:cols},(_,idx)=>idx);const term=search.trim().toLowerCase();
    if(term){const numeric=/^\d+$/.test(term);const match=(idx:number,label?:string)=>numeric?idx*step===Number(term):!!label?.toLowerCase().includes(term);const mr=rs.filter(idx=>match(idx,rowLabels?.[idx])),mc=cs.filter(idx=>match(idx,colLabels?.[idx]));if(mc.length)cs=mc;else rs=mr;}
    const base=(originRow/step)*cols;cs.sort((left,right)=>{const lp=pinned.indexOf(left*step),rp=pinned.indexOf(right*step);if(lp!==rp)return (lp<0?Infinity:lp)-(rp<0?Infinity:rp);if(order==='原序')return left-right;const first=data[base+left],second=data[base+right];if(Number.isNaN(first)||Number.isNaN(second))return Number.isNaN(first)?1:-1;return order==='升序'?first-second:order==='降序'?second-first:Math.abs(second)-Math.abs(first);});return [rs,cs];
  },[rows,cols,search,rowLabels,colLabels,step,pinned,originRow,data,order]);
  const rv=useVirtualizer({count:rowIds.length,getScrollElement:()=>scroll.current,estimateSize:()=>30,overscan:4,paddingStart:30,scrollPaddingStart:30});
  const cv=useVirtualizer({horizontal:true,count:colIds.length,getScrollElement:()=>scroll.current,estimateSize:()=>112,overscan:2,paddingStart:90,scrollPaddingStart:90});
  const row=selected?.[0],col=selected?.[1];
  useEffect(()=>{if(row===undefined||col===undefined)return;const ri=rowIds.indexOf(row),ci=colIds.indexOf(col);if(ri>=0&&ci>=0){rv.scrollToIndex(ri,{align:'auto'});cv.scrollToIndex(ci,{align:'auto'});}},[row,col,rowIds,colIds,rv,cv]);
  useEffect(()=>{if(row!==undefined&&col!==undefined&&(!rowIds.includes(row)||!colIds.includes(col)))setSearch('');},[row,col]);
  const download=()=>{const escape=(text:string)=>`"${text.replaceAll('"','""')}"`;const lines=[['行 / 列',...colIds.map(idx=>colLabels?.[idx]??String(idx*step))].map(escape).join(',')+'\r\n'];for(const rid of rowIds)lines.push([escape(rowLabels?.[rid]??String(rid*step)),...colIds.map(cid=>String(data[rid*cols+cid]))].join(',')+'\r\n');const url=URL.createObjectURL(new Blob(['\uFEFF',...lines],{type:'text/csv;charset=utf-8'})),link=document.createElement('a');link.href=url;link.download='张量切片.csv';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
  const empty = !rowIds.length || !colIds.length;
  return <section className="panel">
    <h3>数值表 <small>Tensor Grid</small></h3>
    <div className="tools">
      <select aria-label="显示精度" value={digits} onChange={event=>setDigits(event.target.value)}>
        {['3','5','7','科学计数'].map(value=><option key={value} value={value}>{value.length===1?`${value} 位小数`:value}</option>)}
      </select>
      <label>排序行 <input type="number" min={0} max={(rows-1)*step} step={step} value={originRow}
        onChange={event=>setSortRow(Math.max(0,Math.min((rows-1)*step,Math.trunc(+event.target.value))))}/></label>
      <select aria-label="列排序" value={order} onChange={event=>setOrder(event.target.value)}>
        {['原序','升序','降序','绝对值降序'].map(name=><option key={name}>{name}</option>)}
      </select>
      <input placeholder="维度索引 / 词元" aria-label="搜索表格" value={search} onChange={event=>setSearch(event.target.value)}/>
      <button disabled={empty} onClick={download}>导出 CSV</button>
    </div>
    <small>按原始行号排序{step>1 && `，预览间隔为 ${step}`}。点击列标题可置顶或取消置顶。导出的是筛选与排序后的切片。</small>
    {empty && <p role="status">当前切片没有匹配项。<button onClick={()=>setSearch('')}>清空搜索</button></p>}
    <div className="grid-scroll" hidden={empty} ref={scroll}>
      <div style={{position:'relative',height:rv.getTotalSize(),width:cv.getTotalSize()}}>
        <div className="grid-head">{cv.getVirtualItems().map(item=>{
          const idx=colIds[item.index], original=idx*step, pinnedHere=pinned.includes(original);
          return <button key={idx} aria-pressed={pinnedHere} style={{left:item.start,width:item.size}}
            onClick={()=>toggle(original)}>{pinnedHere?'★ ':''}{colLabels?.[idx]??original}</button>;
        })}</div>
        {rv.getVirtualItems().map(item=>{
          const rid=rowIds[item.index];
          return <div className="grid-row" key={rid} style={{top:item.start}}>
            <span title={`原始行号 ${rid*step}`}>{rowLabels?.[rid]??rid*step}</span>
            {cv.getVirtualItems().map(cell=>{
              const cid=colIds[cell.index],value=data[rid*cols+cid];
              return <button key={cid} className={row===rid&&col===cid?'active':''} style={{left:cell.start,width:cell.size}}
                onClick={()=>onCellClick?.(rid,cid,value)}>{formatScalar(value,digits==='科学计数'?6:Number(digits),digits==='科学计数')}</button>;
            })}
          </div>;
        })}
      </div>
    </div>
  </section>;
}
