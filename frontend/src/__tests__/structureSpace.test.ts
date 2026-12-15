import {expect, it} from 'vitest';
import {buildStructureSpace, cameraFrame} from '../components/macro/structureSpace';
import {placeLabels} from '../components/macro/labelPlacement';
import type {StructurePart, StructureStage, ModelStructure, StructureKind} from '../components/macro/structureTypes';

const part = (kind:StructureKind,id:string):StructurePart => ({
  id:'layer:0/'+id, kind, label:id, description:'', layer:0, opIds:[],
});
const contents = [
  part('other','input'),part('other','position'),part('other','future-op'),
  part('query','q'),part('key','k'),part('value','v'),part('router','router'),
  ...Array.from({length:8},(_,i)=>part('head','head:'+i)),
  ...Array.from({length:4},(_,i)=>part('expert','expert:'+i)),
];
const layer = (index: number):StructureStage => ({
  ...part('layer','l'),id:'layer:'+index,layer:index,parts: index===0 ? contents : [],edges:[],
});
const graph:ModelStructure = {stages:[layer(0),layer(1)],edges:[],heads:8,kvHeads:4,opLocation:new Map()};

it('剖开只展开所选层的内部，保留整机层匣顺序与间隙',()=>{
  const closed=buildStructureSpace(graph,null);
  const open=buildStructureSpace(graph,'layer:0');
  expect(closed.cases.every(c=>!c.open && c.parts.length===0)).toBe(true);
  expect(open.cases.map(c=>c.stage.id)).toEqual(closed.cases.map(c=>c.stage.id));
  expect(open.focus?.parts).toHaveLength(contents.length);
  const [a,b]=open.cases;
  expect(a.x+a.width/2).toBeLessThan(b.x-b.width/2);
  expect(a.width).toBeGreaterThan(closed.cases[0].width);
  expect(b.open).toBe(false);
});

it('真实投影、每个头和专家占据各自的位置，输入与旋转编码可分别拾取',()=>{
  const space=buildStructureSpace(graph,'layer:0'), deck=space.focus!;
  const positions = deck.parts.map(p=>p.at.join(','));
  expect(new Set(positions).size).toBe(positions.length);
  for(const {at:[x,,z],size} of deck.parts) {
    expect(Math.abs(x)+size/2).toBeLessThan(deck.width/2);
    expect(Math.abs(z)+size/2).toBeLessThan(deck.depth/2);
  }
  const phone=cameraFrame(space,{width:350,height:265});
  const desktop=cameraFrame(space,{width:980,height:380});
  expect(phone.center[0]).toBe(deck.x);
  expect(phone.zoom).toBeGreaterThan(0);
  expect(phone.zoom).toBeLessThan(desktop.zoom);
});

it('切换首尾注意力头时，近景仍以共用的 Q、K、V 三条通道为中心',()=>{
  const space=buildStructureSpace(graph,'layer:0');
  const head=space.focus!.parts.find(p=>p.part.kind==='head')!;
  const viewport={width:946,height:366};
  const shot=cameraFrame(space,viewport,head);
  const last = space.focus!.parts.filter(p=>p.part.kind==='head').at(-1)!;
  expect(shot.center).toEqual([space.focus!.x+head.at[0],.72,0]);
  expect(cameraFrame(space,viewport,last).center[2]).toBe(shot.center[2]);
  expect(shot.zoom).toBeGreaterThan(1.5*cameraFrame(space,viewport).zoom);
  const top = cameraFrame(space,viewport,head,true);
  expect(top.direction[0]).toBe(0);
  expect(top.direction[1]).toBeGreaterThan(top.direction[2]);
  for(const input of space.focus!.parts.filter(p=>['query','key','value'].includes(p.part.kind))) {
    expect((Math.abs(input.at[2]) + input.size / 2)*top.zoom).toBeLessThan(viewport.height/2);
  }
});

it('小屏选中标签与部件之间留出引线，邻近下游的名称仍在画布内部',()=>{
  const labels=placeLabels([
    {x:250,y:155,width:72,height:20,lift:38},
    {x:268,y:165,width:72,height:20,lift:18},
  ],364,286);
  expect(labels[0]!.y+labels[0]!.height).toBe(155-38);
  expect(labels[1]!.y).toBeGreaterThan(labels[0]!.y+labels[0]!.height);
  expect(labels[1]!.x+labels[1]!.width).toBeLessThan(364);
});
