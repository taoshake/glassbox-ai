import { useEffect,useLayoutEffect,useMemo,useRef,useState } from 'react';
import { exactScalar,formatScalar } from '../common/ScalarFormat';
import { axisTicks,cellAt,colorIndex,colorTable,gpuRenderer,initialView,limitView,palettes,zoomAt,type Palette } from './heatmap';
import styles from './MatrixHeatmap.module.css';

const linearLight = Array.from({length:256},(_,value)=>{
  const channel = value / 255;
  return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
});
const paletteLabels: Record<Palette,string> = {RdBu:'橙蓝', Viridis:'蓝绿黄', Magma:'紫橙', AbsLog:'绝对值对数'};

function ColorKey({range, palette}: {range:number[]; palette:Palette}) {
  const [low,high] = range;
  const maximum = Math.max(Math.abs(low),Math.abs(high));
  const [left,right] = palette==='AbsLog' ? [0,maximum] :
    palette==='RdBu' ? [Math.min(low,0),Math.max(0,high)] : [low,high];
  const stops = palettes[palette];
  const colors = palette!=='RdBu' ? stops : low>=0 ? stops.slice(2) : high<=0 ? stops.slice(0,3) : stops;
  const background = left===right ? undefined : 'linear-gradient(90deg, '+colors.map(hex=>'#'+hex).join(',')+')';
  return <span className={styles.colorKey}>
    {palette==='AbsLog' && '幅值 '}{formatScalar(left,3)}
    {background && <><i aria-hidden="true" style={{background}}/>{formatScalar(right,3)}</>}
  </span>;
}
export interface MatrixProps {
  probabilityScale?: boolean;
  data: Float32Array;
  rows: number;
  cols: number;
  selected?: [number,number] | null;
  rowLabels?: string[];
  colLabels?: string[];
  onCellClick?: (row:number,col:number,value:number)=>void;
  originalCoord?: (row:number,col:number)=>number[];
}
export function MatrixHeatmapGL({data,rows,cols,selected,rowLabels,colLabels,onCellClick,originalCoord,probabilityScale=false}:MatrixProps){
  const host=useRef<HTMLDivElement>(null),gpu=useRef<HTMLCanvasElement>(null),cpu=useRef<HTMLCanvasElement>(null),overlay=useRef<HTMLCanvasElement>(null);
  const renderer=useRef<ReturnType<typeof gpuRenderer>>(null),drag=useRef<{x:number;y:number;left:number;top:number;moved:boolean}|null>(null);
  const [size,setSize]=useState([1,1]),[view,setView]=useState(initialView),[chosenPalette,setPalette]=useState<Palette>('RdBu'),[mode,setMode]=useState('对称'),[custom,setCustom]=useState(['-1','1']);
  const [contextVersion,refresh]=useState(0),[hover,setHover]=useState<[number,number]|null>(null);
  const [clicked,setClicked]=useState<[number,number]|null>(null);
  const palette=probabilityScale?'Viridis':chosenPalette;
  const table=useMemo(()=>colorTable(palette),[palette]);
  const range=useMemo(()=>{
    if(probabilityScale)return [0,1];
    if(mode==='自定义')return custom.map(Number);
    if(mode==='P01–P99'){const sorted=data.filter(Number.isFinite).sort();return [0.01,0.99].map(quantile=>{const position=(sorted.length-1)*quantile,base=Math.floor(position);return sorted.length?sorted[base]+(sorted[Math.ceil(position)]-sorted[base])*(position-base):0;});}
    let low=Infinity,high=-Infinity;for(const value of data)if(Number.isFinite(value)){low=Math.min(low,value);high=Math.max(high,value);}if(low===Infinity)return [0,0];
    const magnitude=Math.max(Math.abs(low),Math.abs(high));return mode==='对称'?[-magnitude,magnitude]:[low,high];
  },[mode,data,custom,probabilityScale]);
  const valid=range.every(Number.isFinite)&&(probabilityScale||mode!=='自定义' ||
    (range[1]>range[0] && custom.every(text=>text.trim()!=='')));
  useLayoutEffect(()=>{const el=host.current!;const measure=()=>setSize([Math.max(1,el.clientWidth),Math.max(1,el.clientHeight)]);measure();const observer=typeof ResizeObserver!=='undefined'?new ResizeObserver(measure):null;observer?.observe(el);window.addEventListener('resize',measure);return()=>{observer?.disconnect();window.removeEventListener('resize',measure);};},[]);
  useLayoutEffect(()=>{const canvas=gpu.current!;const changed=(event:Event)=>{event.preventDefault();refresh(value=>value+1);};canvas.addEventListener('webglcontextlost',changed);canvas.addEventListener('webglcontextrestored',changed);
    try{renderer.current=gpuRenderer(canvas,data,rows,cols);}catch{renderer.current=null;}
    return()=>{renderer.current?.dispose();renderer.current=null;canvas.removeEventListener('webglcontextlost',changed);canvas.removeEventListener('webglcontextrestored',changed);};},[data,rows,cols,contextVersion]);
  useEffect(()=>{const el=host.current!;const wheel=(event:WheelEvent)=>{event.preventDefault();const rect=el.getBoundingClientRect();setView(old=>zoomAt(old,(event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height,Math.exp(-event.deltaY*0.002)));setHover(null);};el.addEventListener('wheel',wheel,{passive:false});return()=>el.removeEventListener('wheel',wheel);},[]);
  const point=selected === undefined ? clicked : selected;
  const row=point?.[0],col=point?.[1];
  useEffect(()=>{if(row===undefined||col===undefined)return;setView(old=>{const x=(col+0.5)/cols,y=(row+0.5)/rows,span=1/old.zoom;if(x>=old.left&&x<old.left+span&&y>=old.top&&y<old.top+span)return old;return limitView({...old,left:x-span/2,top:y-span/2});});},[row,col,rows,cols]);
  useLayoutEffect(()=>{
    const [width,height]=size,ratio=window.devicePixelRatio||1;for(const canvas of [gpu.current!,cpu.current!,overlay.current!]){const targetW=Math.round(width*ratio),targetH=Math.round(height*ratio);if(canvas.width!==targetW)canvas.width=targetW;if(canvas.height!==targetH)canvas.height=targetH;}
    const active=renderer.current;gpu.current!.hidden=!active||!valid;cpu.current!.hidden=!!active||!valid;
    const ctx=overlay.current!.getContext('2d');ctx?.setTransform(ratio,0,0,ratio,0,0);ctx?.clearRect(0,0,width,height);if(!valid||!rows||!cols)return;
    if(active)active.draw(view,range,palette,table);else {const canvas=cpu.current!,paint=canvas.getContext('2d');if(paint){const image=paint.createImageData(canvas.width,canvas.height),xs=Array.from({length:canvas.width},(_,idx)=>Math.min(cols-1,Math.floor((view.left+(idx+0.5)/canvas.width/view.zoom)*cols)));
      for(let py=0;py<canvas.height;py++){const base=Math.min(rows-1,Math.floor((view.top+(py+0.5)/canvas.height/view.zoom)*rows))*cols;for(let px=0;px<xs.length;px++){const value=data[base+xs[px]],dest=(py*canvas.width+px)*4;if(Number.isFinite(value)){const src=colorIndex(value,range,palette)*4;image.data[dest]=table[src];image.data[dest+1]=table[src+1];image.data[dest+2]=table[src+2];}else{image.data[dest]=value===-Infinity?82:255;image.data[dest+1]=Number.isNaN(value)?255:value===-Infinity?20:0;image.data[dest+2]=Number.isNaN(value)?0:value===-Infinity?122:255;}image.data[dest+3]=255;}}paint.putImageData(image,0,0);}}
    if(!ctx)return;const cellW=width*view.zoom/cols,cellH=height*view.zoom/rows,startX=view.left*cols,startY=view.top*rows;
    if(cellW>=44&&cellH>=20){
      ctx.font='12px Consolas, monospace';ctx.textAlign='center';ctx.textBaseline='middle';
      for(let rid=Math.floor(startY);rid<Math.min(rows,startY+height/cellH);rid++)for(let cid=Math.floor(startX);cid<Math.min(cols,startX+width/cellW);cid++){
        const value=data[rid*cols+cid],offset=colorIndex(value,range,palette)*4;
        const rgb=Number.isFinite(value)?table.subarray(offset,offset+3):value===-Infinity?[82,20,122]:Number.isNaN(value)?[255,255,0]:[255,0,255];
        const luminance=0.2126*linearLight[rgb[0]]+0.7152*linearLight[rgb[1]]+0.0722*linearLight[rgb[2]];
        ctx.fillStyle=luminance>0.179?'#000':'#fff';
        ctx.fillText(formatScalar(value,4),(cid-startX+0.5)*cellW,(rid-startY+0.5)*cellH,cellW-4);
      }
    }
    if(row!==undefined&&col!==undefined){
      const x=(col-startX+0.5)*cellW,y=(row-startY+0.5)*cellH;
      ctx.strokeStyle='#162e59';
      if(cellW<44 || cellH<20) {
        ctx.beginPath();ctx.lineWidth=1.25;
        ctx.moveTo(x,0);ctx.lineTo(x,y-cellH/2);ctx.moveTo(x,y+cellH/2);ctx.lineTo(x,height);
        ctx.moveTo(0,y);ctx.lineTo(x-cellW/2,y);ctx.moveTo(x+cellW/2,y);ctx.lineTo(width,y);ctx.stroke();
      }
      ctx.lineWidth=2;ctx.strokeRect(x-cellW/2,y-cellH/2,cellW,cellH);
      if (cellW>5 && cellH>5) {
        ctx.strokeStyle='#fff';ctx.lineWidth=1.25;ctx.strokeRect(x-cellW/2+1.5,y-cellH/2+1.5,cellW-3,cellH-3);
      }
    }
  },[data,rows,cols,size,view,range,table,palette,row,col,contextVersion,valid]);
  const pick=(event:React.PointerEvent)=>{const rect=host.current!.getBoundingClientRect();return cellAt(view,(event.clientX-rect.left)/rect.width,(event.clientY-rect.top)/rect.height,rows,cols);};
  const display=hover??point;
  const visibleCell=display && display[0]>=0 && display[0]<rows && display[1]>=0 && display[1]<cols ? display : null;
  const showRows=rows>0 && rows<=32,showColumns=cols>0 && cols<=32;
  const hasSpecial = useMemo(()=>data.some(value=>!Number.isFinite(value)),[data]);
  return <section className={`panel heat ${styles.heat}`}>
    <div className={styles.header}>
      <h3>{probabilityScale?'注意力概率':'矩阵热力图'}</h3>
      {valid && <ColorKey range={range} palette={palette}/>}
      <div className={styles.controls}>
        {!probabilityScale && <>
          <select aria-label="色带" value={palette} onChange={event=>setPalette(event.target.value as Palette)}>
            {Object.entries(paletteLabels).map(([name,label])=><option value={name} key={name}>{label}</option>)}
          </select>
          <select aria-label="值域" value={mode} onChange={event=>setMode(event.target.value)}>
            {['自动','对称','P01–P99','自定义'].map(name=><option key={name}>{name}</option>)}
          </select>
          {mode==='自定义'&&custom.map((value,idx)=><input key={idx} type="number" aria-label={idx?'上界':'下界'}
            value={value} onChange={event=>setCustom(prev=>prev.map((item,index)=>index===idx?event.target.value:item))}/>)}
        </>}
        <button onClick={()=>setView(initialView)}>重置视图</button><small>{view.zoom.toFixed(1)}×</small>
      </div>
    </div>
    <div className={styles.matrix} data-vector={rows===1 || undefined}>
    {showColumns && <div className={styles.columns} aria-label="热力图列标签">{axisTicks(cols,view.left,view.zoom,size[0],38).map(({index,position,width})=>{
      const label=colLabels?.[index]??`列 ${index}`;
      const tickWidth=Math.min(size[0],Math.max(0,width-2));
      const left=Math.max(0,Math.min(position-tickWidth/2,size[0]-tickWidth));
      return <span key={index} title={label} style={{left,width:tickWidth}}>{label}</span>;
    })}</div>}
    {showRows && <div className={styles.rows} aria-label="热力图行标签">{axisTicks(rows,view.top,view.zoom,size[1],20).map(({index,position})=>{
      const label=rowLabels?.[index]??`行 ${index}`;
      return <span key={index} title={label} style={{top:position}}>{label}</span>;
    })}</div>}
    <div ref={host} className="heat-stage" onPointerDown={event=>{event.currentTarget.setPointerCapture(event.pointerId);drag.current={x:event.clientX,y:event.clientY,left:view.left,top:view.top,moved:false};}}
      onPointerMove={event=>{
        const start=drag.current;
        if(start){
          const dx=event.clientX-start.x,dy=event.clientY-start.y;
          if(Math.abs(dx)+Math.abs(dy)>3)start.moved=true;
          if(start.moved){
            setView(limitView({zoom:view.zoom,left:start.left-dx/size[0]/view.zoom,top:start.top-dy/size[1]/view.zoom}));
            setHover(null);
            return;
          }
        }
        setHover(pick(event));
      }}
      onPointerLeave={()=>setHover(null)} onPointerCancel={()=>{drag.current=null;}} onPointerUp={event=>{const cell=pick(event);if(valid&&cell&&drag.current&&!drag.current.moved){setClicked(cell);onCellClick?.(...cell,data[cell[0]*cols+cell[1]]);}drag.current=null;}}><canvas ref={gpu}/><canvas ref={cpu}/><canvas ref={overlay}/></div></div>
    {visibleCell && valid ? <output className={styles.readout}>
      <span>{rowLabels?.[visibleCell[0]]??'行 '+visibleCell[0]} · {colLabels?.[visibleCell[1]]??'列 '+visibleCell[1]}</span>
      <small>坐标 [{(originalCoord?.(...visibleCell) ?? visibleCell).join(', ')}] · 完整数值</small>
      <strong>{exactScalar(data[visibleCell[0]*cols+visibleCell[1]])}</strong>
    </output>
      : <small>{valid?'滚轮缩放，拖动平移，点格子看完整值':'请输入两个有限数，上界必须大于下界。'}</small>}
    {valid && !probabilityScale && (mode!=='对称'||palette!=='RdBu') && <small className={styles.caption}>
      {palette==='AbsLog' ? '按绝对值的对数着色，同样大小的正负数颜色相同。' :
        palette!=='RdBu' ? '颜色从左到右对应较小到较大的数值。' : '橙色表示负值，蓝色表示正值。'}
      {mode==='P01–P99' && '色带取当前切片有限值的第 1 至第 99 百分位。'}
      {mode==='自定义' && '超出范围时颜色停在色带端点，点选仍读取原始数值。'}
    </small>}
    {hasSpecial && <div className="special-key"><span>深紫 −∞（掩码）</span><span>洋红 +∞</span><span>亮黄 NaN</span></div>}</section>;
}
export default MatrixHeatmapGL;
