import { useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw } from 'lucide-react';
import type { TraceSummary } from '../../types/api';
import { CameraGestures, type DragMode } from '../common/CameraGestures';
import SpatialLesson from '../spatial/SpatialLesson';
import type { MathSource } from '../spatial/spatialTypes';
import styles from './FirstLesson.module.css';

export default function ClassroomMath({trace,focus,attention,close}:{
  trace:TraceSummary;focus:number;attention:boolean;close:()=>void;
}){
  const dialog=useRef<HTMLDialogElement>(null);
  const [drag,setDrag]=useState<DragMode>('orbit');
  const [revision,reset]=useState(0);
  const source=useMemo<MathSource>(()=>({trace,token:focus,head:0,classroom:attention?'attention':'lookup',
    op:trace.ops.find(op=>attention?op.layer_idx===0&&op.op_type==='attn.pv_matmul':op.op_type==='embed_lookup')
  }),[trace,attention,focus]);
  useEffect(()=>{
    const el=dialog.current!;
    el.showModal();
    return ()=>el.close();
  },[]);
  return <dialog className={styles.mathRoom} ref={dialog} onCancel={close} aria-label="课堂三维演算">
    <SpatialLesson night source={source} revision={revision} close={close} dragMode={drag}
      reducedMotion={window.matchMedia('(prefers-reduced-motion: reduce)').matches}
      tools={<div className={styles.mathTools}>
        <CameraGestures mode={drag} onMode={setDrag}/>
        <button type="button" aria-label="复位演算视角" title="复位演算视角" onClick={()=>reset(v=>v+1)}><RotateCcw size={16}/></button>
      </div>}/>
  </dialog>;
}
