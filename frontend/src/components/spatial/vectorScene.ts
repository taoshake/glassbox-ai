import { Vector3 } from 'three';
import type { Point, VectorTerm, Vectors } from './spatialTypes';
import { add, chapterIndex, diff, Drawing, length, mix, mul, smooth, zero } from './drawing';
import { short } from './lessonData';

function endpoints(scene:Vectors) {
  return [zero,scene.result.value,...scene.terms.flatMap(t=>t.product && t.start
    ? [t.value,t.product,t.start,add(t.start,t.product)] : [t.value]),
    ...(scene.intermediate?[scene.intermediate.value]:[])];
}

function commonScale(scene:Vectors) {
  const far=Math.max(...endpoints(scene).map(length));
  return far>0?2.28/far:1;
}

/** The entire camera, grid included, moves in only after the weights have
 * finished shortening the arrows. There is no per-arrow normalization. */
export function focusFactor(scene:Vectors) {
  if(scene.mode==='normalize'){
    const input=length(scene.terms[0].value);
    const ratio=input>0?length(scene.intermediate!.value)/input:1;
    return ratio>5 ? Math.min(64,ratio*.44):1;
  }
  if(scene.mode!=='weight')return 1;
  const original=Math.max(...scene.terms.map(t=>length(t.value)));
  const weighted=Math.max(length(scene.result.value),...scene.terms.flatMap(t=>[
    length(t.start!),length(t.product!),length(add(t.start!,t.product!))
  ]));
  if(weighted===0||original/weighted<1.7)return 1;
  return Math.min(5,original/weighted*.85);
}

// Fit all phases together. A short update in one corner should not be
// confined to a tiny fraction of the canvas by an arbitrarily large grid.
export function vectorFrame(scene:Vectors,focus=0) {
  const direction=initialView(scene);
  const target=new Vector3();
  if(scene.mode==='rotate'||scene.mode==='lookup')return {width:7.65,height:5.85,target,direction};
  const z=new Vector3(...direction).normalize();
  const x=new Vector3(0,1,0).cross(z).normalize(),y=z.clone().cross(x);
  const scale=commonScale(scene);
  const zoom=scene.mode==='weight'?1+(focusFactor(scene)-1)*focus:1;
  const all=endpoints(scene);
  if(scene.mode==='weight')for(const entry of scene.terms) {
    const index=all.indexOf(entry.value);
    if(index!==-1)all[index]=mul(entry.value,1/zoom);
  }
  const points=all.map(p=>new Vector3(...p).multiplyScalar(scale));
  const span=(axis:Vector3)=>{
    const dots=points.map(p=>p.dot(axis)),min=Math.min(...dots),max=Math.max(...dots);
    target.addScaledVector(axis,(min+max)*.5);
    return max-min;
  };
  const width=Math.max(4.4/zoom,span(x)+2.1/zoom);
  const height=Math.max(3.15/zoom,span(y)+1.52/zoom);
  return {target,direction,width,height};
}

/** A fixed scale throughout an addition keeps the geometry honest. Select a
 * starting angle with visible separation using only the displayed coordinates. */
export function initialView(scene:Vectors) {
  if(scene.mode==='rotate')return [0.24,.36,1] as Point;
  if(scene.axes.length<=2)return [0,.2,1] as Point;
  const pts=endpoints(scene);
  const candidates:Point[]=[[.65,.49,1],[-.55,.42,1],[1,.51,-.52],[-1,.36,-.68],[.33,.78,-1],[-.31,.84,1],
    [1,.43,.42],[-.35,.38,1],[-1,.56,.38],[.06,.3,-1]];
  const distinct=pts.filter((p,i)=>pts.slice(0,i).every(q=>length(diff(p,q))>1e-7));
  let best=candidates[0],max=-Infinity;
  for(const dir of candidates) {
    const z=new Vector3(...dir).normalize();
    const x=new Vector3(0,1,0).cross(z).normalize(),y=z.clone().cross(x);
    const points=distinct.map(p=>new Vector3(...p));
    let grade=0;
    points.forEach((a,i)=>{
      for(const b of points.slice(0,i)){
        const v=a.clone().sub(b).normalize();
        grade+=Math.hypot(v.dot(x),v.dot(y)*.75);
      }
    });
    if(grade>max){max=grade;best=dir;}
  }
  return best;
}

function grid(draw:Drawing,scene:Vectors,scale:number,magnification:number) {
  const flat=scene.mode==='rotate';
  const plane=(x:number,y:number):Point=>flat?[x,y,0]:[x,0,y];
  const fade=(x:number,y:number)=>Math.max(0,1-Math.hypot(x,y)/6.2);
  for(let i=-13;i<=13;i++) {
    const u=i*.46*magnification;
    for(let j=-12;j<12;j++) {
      const a=j*.5,b=a+.5, intensity=fade(u,a+.25)*(i%2?.24:.38);
      if(intensity<.02)continue;
      draw.line(plane(u,a),plane(u,b),'faint',intensity);
      draw.line(plane(a,u),plane(b,u),'faint',intensity);
    }
  }
  scene.axes.forEach((axis,i)=>{
    const along=(d:number):Point=>[i===0?d:0,i===1?d:0,i===2?d:0];
    const extent=flat ? 2.45 : i===1?2.55:3;
    draw.arrow(along(-extent),along(extent),'faint',.74,.012);
    for(let step=-5;step<=5;step++)draw.dot(along(.46*step),'faint',.021,.68);
    draw.label({text:'x'+axis.replace(/[0-9]/g,digit=>'₀₁₂₃₄₅₆₇₈₉'[+digit]),at:along(extent+.2),ink:'faint',role:'axis'});
  });
  draw.dot(zero,'ink',.047);
  draw.label({at:zero,text:'0',dx:-9,dy:12,role:'axis',ink:'faint'});
  if(flat){
    const radius=length(scene.terms[0].value)*scale;
    draw.arc(zero,radius,0,Math.PI*2,'cyan',.55);
  }
}

export function normLens(scene:Vectors,t:number) {
  return scene.mode==='normalize'?focusFactor(scene)**(1-smooth(t,.12,.47)):1;
}

export function vectorScene(scene:Vectors,time:number,follow=true) {
  const draw=new Drawing();
  const scale=commonScale(scene);
  const at=(v:Point)=>mul(v,scale);
  const step=chapterIndex(time);
  const middle=smooth(time,.12,.47),late=smooth(time,.56,.91);
  const result=at(scene.result.value);
  const magnification=follow?normLens(scene,time):1;
  grid(draw,scene,scale,magnification);
  const mark=(t:VectorTerm,p:Point,from:Point=zero,opacity=1) => {
    const v=diff(p,from);
    const anchor=length(v)<.05?p:add(p,mul(v,.05/length(v)));
    draw.label({text:t.symbol+' · '+t.name,at:anchor,ink:t.ink,anchor:from,role:'term',opacity,
      jump:t.key===undefined?undefined:{axis:'key',index:t.key},hot:t.key!==undefined && scene.active===t.key});
  };
  function project(p:Point,ink:VectorTerm['ink']) {
    const flat:Point=scene.mode==='rotate'?[p[0],0,0]:[p[0],0,p[2]];
    draw.dashed(p,flat,ink,.7);
    draw.dashed(flat,[0,0,flat[2]],ink,.52);
    draw.dashed(flat,[flat[0],0,0],ink,.52);
    if(scene.mode==='rotate')draw.dashed(p,[0,p[1],0],ink,.56);
  }
  if(scene.mode==='weight'){
    const sum=smooth(time,.78,1);
    const connect=smooth(time,.55,.83);
    for(const [i,t] of scene.terms.entries()){
      const anchor=mul(at(t.start!),connect);
      const value=at(mix(t.value,t.product!,middle));
      const end=add(anchor,value);
      const active=t.key===scene.active;
      if(middle>.02 && (active || t.factor===0)){
        draw.dashed(zero,at(t.value),t.ink,(1-connect)*.49);
      }
      if(active && middle<.97) project(end,t.ink);
      if(length(value)>0) {
        draw.arrow(anchor,end,t.ink,active?1:.88,active?.037:.027);
        if(connect>.05)draw.dot(anchor,t.ink,.045);
        const weight=t.factor!;
        const symbol=t.symbol.replace(/\d/g,c=>'₀₁₂₃₄₅₆₇₈₉'[+c]);
        mark({...t,symbol:step===0?symbol:step===1?short(weight,3)+' × '+symbol:symbol.replace('V','C')},end,anchor);
      } else if(active||scene.terms.length<=4) {
        if(!connect)draw.dot(anchor,t.ink,.043);
        const place=t.factor===0?at(t.value):anchor;
        draw.label({at:place,role:'term',ink:t.ink,text:((t.key??0)+1)+' · '+t.name+(t.factor===0?' × 0':' · 零向量'),anchor:zero,
          jump:{axis:'key',index:t.key!},hot:active,dy:23+i*3});
      }
    }
    if(sum>.01) {
      const tip=mul(result,sum);
      project(tip,'gold');
      draw.arrow(zero,tip,'gold',1,.038);
      mark(scene.result,tip);
    }
  } else if(scene.mode==='add') {
    const [a,b]=scene.terms;
    const x=at(a.value),delta=at(b.value);
    const from=mul(x,middle);
    const end=add(from,delta);
    project(x,a.ink);
    draw.arrow(zero,x,a.ink);
    draw.arrow(from,end,b.ink,1,.035);
    mark(a,x);mark(b,end,from);
    if(middle>.02){
      draw.dashed(zero,delta,b.ink,.57);
      draw.dashed(delta,add(x,delta),a.ink,.62);
    }
    if(late>.01){
      draw.arrow(zero,mul(result,late),'gold',1,.038);
      mark(scene.result,mul(result,late));
    }
  } else if(scene.mode==='rotate'){
    const t=scene.terms[0];
    const a=at(t.value),angle=scene.angle!,theta=Math.atan2(a[1],a[0]);
    const turn=smooth(time,.1,.78),r=length(a);
    // Interpolation illustrates the path. The final point is always the saved
    // output, including any YaRN coefficient applied to cos and sin.
    const radius=r+(length(result)-r)*turn, alpha=theta+angle*turn;
    const tip:Point=turn===1?result:[Math.cos(alpha)*radius,Math.sin(alpha)*radius,0];
    draw.dashed(zero,a,'cyan',.75);
    draw.dot(a,'cyan',.052);
    mark(t,a);
    if(turn>.001 && angle!==0){
      const from=Math.max(theta,alpha-2*Math.PI);
      draw.arc(zero,r*.59,from,alpha,'pink',1,.017);
      draw.arc(zero,r,from,alpha,'pink',.9,.012);
      const bisect=(from+alpha)/2;
      draw.label({at:[Math.cos(bisect)*r*.83,Math.sin(bisect)*r*.83,0],role:'term',ink:'pink',text:'α',anchor:zero});
    }
    const ink=turn<.01?'cyan':turn<1?'pink':'gold';
    project(tip,ink);
    draw.arrow(zero,tip,ink,1,.035);
    if(turn>.99)mark(scene.result,tip);
  } else if(scene.mode==='normalize'){
    const base=scene.terms[0],normalized=scene.intermediate!;
    const a=at(base.value),b=at(normalized.value);
    // The input can be 50× shorter than its normalized counterpart. A labelled
    // close-up pulls back on the same scale as the grid, with no change to
    // either endpoint's components in the numerical readout.
    const ratio=length(a)>0?length(b)/length(a):1;
    const portion=ratio>5?(ratio**middle-1)/(ratio-1):middle;
    const tip=mul(mix(mix(a,b,portion),result,late),magnification);
    const item=[base,normalized,scene.result][step];
    if(magnification===1)draw.dashed(zero,b,'pink',.45);
    draw.arrow(zero,tip,item.ink,1,.041);
    if(middle>.06)draw.dot(mul(a,magnification),base.ink,.048);
    project(tip,item.ink);mark(item,tip);
  } else if(scene.lookup){
    const {text,id}=scene.lookup;
    const a:Point=[-2.35,1.25,0],b:Point=[-2.35,-.17,0];
    draw.label({at:a,role:'large',text,ink:'cyan'});
    draw.label({at:b,role:'term',text:'E['+id+', :]',ink:'pink',opacity:.4+.6*middle});
    draw.bridge(add(a,[0,-.45,0]),add(b,[0,.32,0]),'pink',middle,true);
    draw.bridge(add(b,[.65,0,0]),zero,'gold',smooth(time,.42,.65),true);
    const tip=mul(result,.03+.97*late);
    draw.dashed(zero,result,'gold',.42);
    draw.arrow(zero,tip,'gold',1,.035);
    if(late>.08){project(tip,'gold');mark(scene.result,tip);}
  }
  return draw;
}
