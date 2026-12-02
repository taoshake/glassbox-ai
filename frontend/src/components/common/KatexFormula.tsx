import katex from 'katex';
import { useMemo } from 'react';
export function KatexFormula({latex}:{latex:string}) {
  const html=useMemo(()=>katex.renderToString(latex,{trust:false,throwOnError:false,strict:'ignore',maxExpand:500,maxSize:12}),[latex]);
  return <div className="formula" style={{overflowX:'auto', overflowY:'hidden', paddingBlock:'.25em'}}
    dangerouslySetInnerHTML={{__html:html}}/>;
}
