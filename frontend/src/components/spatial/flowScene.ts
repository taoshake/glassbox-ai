import { Drawing, mix, smooth } from './drawing';
import type { Flow, Point, Scalar } from './spatialTypes';
import { short } from './lessonData';

export function cellText(value:Scalar) {
  const s=short(value,4);
  if(typeof value==='number')return s.replace(/-/g,'−');
  const letters=Array.from(s);
  return letters.length>7?letters.slice(0,6).join('')+'…':s;
}

export function rowGap(count:number,vertical:number) {
  return Math.min(1.55,Math.min(.95,4.10/Math.max(1,count-1))*vertical);
}

export function flowScene(flow:Flow,t:number,vertical=1) {
  const draw=new Drawing(),n=flow.columns.length;
  const count=flow.indices.length,reduced=!!flow.collect;
  const gap=rowGap(count,vertical);
  const top=(count-1)*gap/2;
  const rowY=(i:number)=>top-i*gap-.24;
  const span=n+(reduced?1:0);
  const step=span===2?5.8:span===3?4.3:3.54;
  const colX=(j:number)=>.37+(j-(span-1)/2)*step;
  const z=(j:number)=>(j-(span-1)/2)*.54;
  const selected=flow.indices.indexOf(flow.active);
  const isMultiply=flow.operators[0]==='×';
  const collectX=colX(n);
  const tip:Point=[collectX,-.23,z(n)];
  const jump=(i:number)=>flow.choose?{axis:flow.choose,index:flow.indices[i]}:undefined;
  // Arrive column by column, keeping previously read operands in place.
  const arrival=(j:number,i:number)=>{
    if(j===0||j===1&&isMultiply)return 1;
    const delay=(isMultiply?.19:n===2?.53:j===1?.14:j===2&&reduced?.32:j===2&&n===4?.4:.62)+.014*i;
    return smooth(t,delay,delay+.16);
  };
  function bracket(x:number,y:number,h:number,depth:number,sign:number,j:number) {
    const p:Point=[x,y-h/2,depth],q:Point=[x,y+h/2,depth];
    const ink=flow.columns[j].ink;
    const strength=.4+.6*arrival(j,0);
    draw.line(p,q,ink,strength,.016);
    draw.line(p,[x+sign*.155,p[1],depth],ink,strength,.02);
    draw.line(q,[x+sign*.155,q[1],depth],ink,strength,.02);
    draw.line(p,[x,p[1],depth-.28],ink,.37,.012);
    draw.line(q,[x,q[1],depth-.28],ink,.37,.012);
    draw.line([x,p[1],depth-.28],[x,q[1],depth-.28],ink,.29);
  }
  for(let i=0;i<count;i++){
    const y=rowY(i),active=i===selected;
    const label=flow.labels[i];
    draw.label({at:[colX(0)-1.88,y,z(0)],text:cellText(label),role:'word',ink:active?'cyan':'faint',hot:active,jump:jump(i)});
    if(active&&!flow.transform){
      for(const sign of [-1,1]){
        const Y=y+sign*gap*.46;
        draw.line([colX(0)-1.07,Y,z(0)],[colX(n-1)+1.07,Y,z(n-1)],'cyan',.28);
      }
    }
  }
  for(const [j,c] of flow.columns.entries()){
    const x=colX(j),depth=z(j);
    const half=1.08;
    const height=top*2+gap*.93;
    bracket(x-half,-.24,height,depth,1,j);bracket(x+half,-.24,height,depth,-1,j);
    draw.label({at:[x,rowY(0)+gap*.5+.5,depth],role:'title',text:c.symbol+'  '+c.name,ink:c.ink});
    for(const [i,value] of c.values.entries()){
      const y=rowY(i),active=i===selected;
      const jumpTo=jump(i);
      const arrived=arrival(j,i);
      if(c.probability && typeof value==='number' && value>0){
        const center:Point=[x-.76,y,depth];
        draw.dot(center,c.ink,.19*Math.sqrt(value),.18+.74*arrived);
      }
      const masked=value===-Infinity;
      const cell:Point=[x+(c.probability?.13:0),y,depth+(1-arrived)*1.1];
      draw.label({at:cell,text:cellText(value),role:'value',ink:masked?'faint':c.ink,hot:active,
        jump:jumpTo,opacity:.26+.74*arrived,marked:masked});
      if(j>0){
        const prev=colX(j-1),op=flow.operators[j-1];
        const a:Point=[prev+half,y,z(j-1)],b:Point=[x-half,y,depth];
        const wave=isMultiply&&j===1?smooth(t,.055+i*.014,.24+i*.014):arrived;
        if(flow.transform) {
          // A module can mix dimensions. Don't imply an elementwise operation
          // by wiring input i directly to output i.
          const center=(prev+x)/2;
          draw.bridge(a,[center-.85,-.24,0],'cyan',smooth(t,.11+i*.022,.42+i*.022),active);
          draw.bridge([center+.85,-.24,0],b,'gold',smooth(t,.54+i*.022,.85+i*.022),active);
          if(i===0)draw.label({at:[center,-.24,0],ink:'mint',text:flow.transform,role:'title'});
        } else if(op) {
          if(op==='→'){
            draw.bridge(a,b,c.ink,wave,active,active?.87:.45);
            if(active && wave>0 && wave<1){
              const pos=mix(a,b,wave);
              pos[2]+=3.48*wave*(1-wave);
              draw.label({at:pos,role:'hint',text:cellText(value),ink:c.ink,dy:-15,opacity:Math.sin(wave*Math.PI)});
            }
          } else {
            if(active){
              draw.bridge(a,b,c.ink,wave,true,.78);
            }
            draw.label({at:[(x+prev)/2,y,depth+.13],ink:active?'ink':'faint',text:op,role:'op',opacity:active?1:.7});
          }
        }
      }
      if(reduced && j===n-1) {
        const u=smooth(t,.59+i*.032,.71+i*.032);
        const end:Point=[collectX-.96,tip[1],tip[2]];
        draw.bridge([x+half,y,depth],end,c.ink,u,active,1.2+i*.04);
      }
    }
  }
  if(flow.collect){
    const progress=smooth(t,.82,.96);
    const part=Math.min(count-1,Math.floor((t-.71)/.032));
    const partial=flow.collect.cumulative && part>=0 && t<.96;
    const answer=partial?flow.collect.cumulative![part]:flow.collect.value;
    const label=partial?'前 '+(flow.indices[part]+1)+' 项':flow.collect.label;
    draw.label({at:[tip[0],tip[1]+.84,tip[2]],text:label,role:'title',ink:'gold'});
    draw.label({at:tip,text:cellText(answer),role:'value',ink:'gold',hot:true,opacity:partial?1:.26+.74*progress});
    draw.label({at:[tip[0]-1.03,tip[1],tip[2]],text:flow.collect.operator,role:'op',ink:'gold'});
    draw.line([tip[0]-.88,tip[1]-.36,tip[2]],[tip[0]+.88,tip[1]-.36,tip[2]],'gold',.5+.5*progress,.017);
  }
  return draw;
}
