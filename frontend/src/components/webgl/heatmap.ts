export interface View {zoom:number; left:number; top:number}
export const initialView:View={zoom:1,left:0,top:0};
/** Place ticks at visible cell centres, thinning them when they would overlap. */
export function axisTicks(count: number, origin: number, zoom: number, pixels: number, spacing: number) {
  const cell = pixels * zoom / count;
  if (!count || pixels < 1) return [];
  const stride = Math.max(1, Math.ceil(spacing / cell));
  const first = Math.max(0, Math.ceil((origin * count - 0.5) / stride) * stride);
  const ticks: {index: number; position: number; width: number}[] = [];
  for (let index = first; index < count; index += stride) {
    const position = (index + 0.5 - origin * count) * cell;
    if (position >= pixels) break;
    ticks.push({index, position, width: stride * cell});
  }
  return ticks;
}
const clamp=(value:number,low:number,high:number)=>Math.min(high,Math.max(low,value));
export function limitView(view:View):View { const max=1-1/view.zoom;return {...view,left:clamp(view.left,0,max),top:clamp(view.top,0,max)}; }
export function zoomAt(view:View,x:number,y:number,factor:number):View { const zoom=clamp(view.zoom*factor,1,80),delta=1/view.zoom-1/zoom;return limitView({zoom,left:view.left+x*delta,top:view.top+y*delta}); }
export function cellAt(view:View,x:number,y:number,rows:number,cols:number):[number,number]|null {
  if(x<0||y<0||x>=1||y>=1||!rows||!cols)return null;
  return [Math.min(rows-1,Math.floor((view.top+y/view.zoom)*rows)),Math.min(cols-1,Math.floor((view.left+x/view.zoom)*cols))];
}
export const palettes={RdBu:['c55122','f1a86e','f5f8fd','80adee','205bca'],Viridis:['440154','3b528b','21918c','5ec962','fde725'],Magma:['000004','51127c','b73779','fc8961','fcfdbf'],AbsLog:['111827','24536c','ec9e42','fff5a4']};
export type Palette=keyof typeof palettes;
export function colorTable(name:Palette){
  const stops=palettes[name].map(hex=>[0,2,4].map(start=>parseInt(hex.slice(start,start+2),16)));
  const table=new Uint8Array(256*4);for(let idx=0;idx<256;idx++){const pos=idx/255*(stops.length-1),base=Math.floor(pos);for(let channel=0;channel<3;channel++)table[idx*4+channel]=Math.round(stops[base][channel]+(stops[Math.min(base+1,stops.length-1)][channel]-stops[base][channel])*(pos-base));table[idx*4+3]=255;}return table;
}
export function colorIndex(value:number,range:number[],palette:Palette){const [low,high]=range,abs=Math.max(Math.abs(low),Math.abs(high));
  const fraction=palette==='AbsLog'?(abs?Math.log1p(Math.abs(value))/Math.log1p(abs):0):palette==='RdBu'?0.5+(value<0?value/(Math.abs(Math.min(low,0))||1):value/(Math.max(high,0)||1))*0.5:high===low?0.5:(value-low)/(high-low);
  return Math.round(clamp(fraction,0,1)*255);
}
const vertex=`#version 300 es
void main(){ vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(p*2.-1.,0.,1.); }`;
const fragment=`#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D matrix, lut; uniform vec2 viewport, origin, domain; uniform float zoom; uniform int mode; out vec4 pixel;
float logOne(float x){return x<0.0001?x:log(1.+x);}
void main(){vec2 screen=gl_FragCoord.xy/viewport;screen.y=1.-screen.y;ivec2 size=textureSize(matrix,0); ivec2 coord=clamp(ivec2((origin+screen/zoom)*vec2(size)),ivec2(0),size-1);
float val=texelFetch(matrix,coord,0).r; if(isnan(val)){pixel=vec4(1.,1.,0.,1.);return;} if(isinf(val)){pixel=val<0.?vec4(0.32,0.08,0.48,1.):vec4(1.,0.,1.,1.);return;}
float lo=domain.x,hi=domain.y, magnitude=max(abs(lo),abs(hi));float t;
if(mode==3)t=magnitude==0.?0.:logOne(abs(val))/logOne(magnitude);else if(mode==0){float divisor=val<0.?abs(min(lo,0.)):max(hi,0.);t=0.5+0.5*(val/(divisor==0.?1.:divisor));}else t=hi==lo?0.5:(val-lo)/(hi-lo);
pixel=texelFetch(lut,ivec2(int(round(clamp(t,0.,1.)*255.)),0),0);}`;
export function gpuRenderer(canvas:HTMLCanvasElement,data:Float32Array,rows:number,cols:number){
  const gl=canvas.getContext('webgl2',{antialias:false}); if(!gl)return null;
  gl.getExtension('EXT_color_buffer_float');
  if(Math.max(rows,cols)>gl.getParameter(gl.MAX_TEXTURE_SIZE)||!rows||!cols)return null;
  const program=gl.createProgram()!,matrix=gl.createTexture(),lut=gl.createTexture();
  const dispose=()=>{gl.deleteTexture(matrix);gl.deleteTexture(lut);gl.deleteProgram(program);};
  for(const [kind,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]] as const){const shader=gl.createShader(kind)!;gl.shaderSource(shader,source);gl.compileShader(shader);gl.attachShader(program,shader);gl.deleteShader(shader);}
  gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS)){dispose();return null;}
  gl.useProgram(program);
  const bind=(unit:number,texture:WebGLTexture|null)=>{gl.activeTexture(gl.TEXTURE0+unit);gl.bindTexture(gl.TEXTURE_2D,texture);for(const param of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,param,gl.NEAREST);};
  const loc=(name:string)=>gl.getUniformLocation(program,name);
  bind(0,matrix);gl.texImage2D(gl.TEXTURE_2D,0,gl.R32F,cols,rows,0,gl.RED,gl.FLOAT,data);if(gl.getError()!==gl.NO_ERROR){dispose();return null;}
  bind(1,lut);gl.uniform1i(loc('matrix'),0);gl.uniform1i(loc('lut'),1);
  return {dispose,draw(view:View,range:number[],palette:Palette,table:Uint8Array){gl.viewport(0,0,canvas.width,canvas.height);gl.uniform2f(loc('viewport'),canvas.width,canvas.height);gl.uniform2f(loc('origin'),view.left,view.top);gl.uniform2f(loc('domain'),range[0],range[1]);gl.uniform1f(loc('zoom'),view.zoom);gl.uniform1i(loc('mode'),Object.keys(palettes).indexOf(palette));gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,256,1,0,gl.RGBA,gl.UNSIGNED_BYTE,table);gl.drawArrays(gl.TRIANGLES,0,3);}};
}
