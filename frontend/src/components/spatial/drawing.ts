import type { Axis, Ink, Point } from './spatialTypes';

export const darkColors = {
  cyan:'#62d5ff', pink:'#ff8eb9', gold:'#ffd475', mint:'#60e3bd', lilac:'#bea6ff', blue:'#8ea7ff',
  peach:'#ffad8c',ink:'#f0f6ff',faint:'#91a9c6',background:'#101b32'
};
export const lightColors = {
  cyan:'#0862bb',pink:'#bd2867',gold:'#a45006',mint:'#05745c',lilac:'#7244c8',blue:'#364cce',
  peach:'#ad4424',ink:'#122542',faint:'#65748c',background:'#f4f8ff'
};
export type Palette=typeof darkColors;
export function paintMath(s:string,colors:Palette){
  return s.replace(/\\textcolor\{(\w+)\}/g,(_,key:Ink)=>'\\textcolor{'+colors[key]+'}');
}
export const zero:Point=[0,0,0];
export const add=(a:Point,b:Point):Point=>[a[0]+b[0],a[1]+b[1],a[2]+b[2]];
export const mul=(a:Point,x:number):Point=>[a[0]*x,a[1]*x,a[2]*x];
export const diff=(a:Point,b:Point)=>add(a,mul(b,-1));
export const length=(a:Point)=>Math.hypot(...a);
export const mix=(a:Point,b:Point,t:number)=>add(a,mul(diff(b,a),t));
export const smooth=(t:number,from:number,to:number)=>{
  const f=Math.min(1,Math.max(0,(t-from)/(to-from)));
  return f*f*(3-2*f);
};
export const chapterIndex=(p:number)=>p<.19 ? 0 : p<.65 ? 1 : 2;
export const chapterTimes=[0,.5,1];
export type Jump={axis:Axis;index:number};
export interface Caption {
  at: Point;
  text:string;
  ink:Ink;
  opacity?:number;
  role?: 'axis'|'term'|'large'|'value'|'op'|'hint'|'title'|'legend'|'word';
  jump?:Jump;
  hot?:boolean;
  anchor?:Point;
  marked?:boolean;
  dx?:number;
  dy?:number;
  max?:number;
}
export interface Stroke {a:Point;b:Point;ink:Ink;strength:number;radius:number;cone?:boolean}
export interface Ball {at:Point;ink:Ink;radius:number;strength:number}
export class Drawing {
  strokes:Stroke[]=[];
  dots:Ball[]=[];
  labels:Caption[]=[];
  line(a:Point,b:Point,ink:Ink,strength=1,radius=0) {
    this.strokes.push({a,b,ink,strength,radius});
  }
  dot(at:Point,ink:Ink,radius=.045,strength=1){
    if(radius>0)this.dots.push({at,ink,radius,strength});
  }
  label(c:Caption){if((c.opacity??1)>.02)this.labels.push(c);}
  dashed(a:Point,b:Point,ink:Ink,strength=.6,dash=.085){
    const steps=Math.min(60,Math.ceil(length(diff(b,a))/dash));
    for(let i=0;i<steps;i+=2)this.line(mix(a,b,i/steps),mix(a,b,(i+1)/steps),ink,strength);
  }
  arrow(a:Point,b:Point,ink:Ink,strength=1,radius=.027){
    const size=length(diff(b,a));
    if(size<.018) {this.dot(b,ink,.045,strength);return;}
    const width=Math.min(radius,size*.09);
    const base=mix(b,a,Math.min(.38,width*8/size));
    this.line(a,base,ink,strength,width);
    this.strokes.push({a:base,b,ink,strength,radius:width*3,cone:true});
  }
  path(points:Point[],ink:Ink,strength:number,radius=0) {
    for(let i=1;i<points.length;i++)this.line(points[i-1],points[i],ink,strength,radius);
  }
  arc(center:Point,r:number,from:number,to:number,ink:Ink,strength:number,radius=0){
    const count=Math.max(1,Math.ceil(Math.min(Math.PI*2,Math.abs(to-from))*16));
    const points=Array.from({length:count+1},(_,i)=>{
      const t=from+(to-from)*i/count;
      return add(center,[Math.cos(t)*r,Math.sin(t)*r,0]);
    });
    this.path(points,ink,strength,radius);
  }
  /** A connection bends in front of the operands so the travelling point
   * remains attached to both endpoints when the viewer orbits the scene. */
  bridge(a:Point,b:Point,ink:Ink,t:number,active:boolean,bow=.65){
    const along=(u:number)=>add(mix(a,b,u),[0,0,4*u*(1-u)*bow]);
    const points=Array.from({length:17},(_,i)=>along(i/16));
    this.path(points,ink,active?.58:.23);
    if(t>0&&t<1) {
      this.dot(along(t),ink,active?.088:.047,active?1:.8);
      if(active) for(let i=1;i<=5;i++)this.dot(along(Math.max(0,t-i*.023)),ink,.048-i*.006,.92-i*.12);
    }
  }
}
