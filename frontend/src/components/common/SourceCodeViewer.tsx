import { useEffect,useState } from 'react';
import { api } from '../../api/client';
import type { SourceRef,SourceResponse } from '../../types/api';
export function SourceCodeViewer({file,start_line,end_line}:SourceRef){
  const [source,setSource]=useState<SourceResponse|null>(null),[error,setError]=useState('');
  useEffect(()=>{let live=true;setSource(null);setError('');api.source({file,start_line:Math.max(1,start_line-2),end_line:end_line+2}).then(value=>{if(live)setSource(value);}).catch(reason=>{if(live)setError(String(reason));});return()=>{live=false;};},[file,start_line,end_line]);
  return <section><h3>参考源码 (MiniMind)</h3><small>{file}</small><pre>{source?source.lines.map(({line,text})=><div key={line} className={line>=start_line&&line<=end_line?'source-active':''}>{line} │ {text}</div>):error||'正在读取源码…'}</pre></section>;
}
