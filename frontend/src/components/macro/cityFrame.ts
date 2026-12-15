import { Vector3 } from 'three';
import type { buildCityLayout, Point3 } from './cityLayout';

type City=ReturnType<typeof buildCityLayout>;

export function cityCorners(city:City):Point3[] {
  const points:Point3[]=[];
  function box([x,y,z]:Point3,[w,h,d]:Point3){
    for(const i of [-1,1])for(const j of [-1,1])for(const k of [-1,1])
      points.push([x+i*w/2,y+j*h/2,z+k*d/2]);
  }
  for(const deck of city.decks)box([0,-.16,deck.z],[deck.width,.28,deck.depth]);
  for(const block of city.blocks)box(block.position,block.size);
  return points;
}

/** Fit each corner in the perspective frustum. In landscape the Z axis
 * of the layer sequence runs left to right, leaving space above for labels. */
export function cityFrame(city:City,width:number,height:number,fov:number){
  const aspect=width/height,wide=aspect>1.2;
  const target=new Vector3(...city.bounds.center);
  target.y=city.bounds.height*.36;
  const direction=new Vector3(...(wide?[-1,.63,.25]:[-.48,1,.95])).normalize();
  const right=new Vector3(0,1,0).cross(direction).normalize();
  const up=direction.clone().cross(right);
  const half=Math.tan(fov*Math.PI/360);
  const horizontal=half*aspect*.91,vertical=half*.81;
  let distance=1;
  const local=new Vector3();
  for(const corner of cityCorners(city)){
    local.set(...corner).sub(target);
    distance=Math.max(distance,local.dot(direction)+Math.max(Math.abs(local.dot(right))/horizontal,Math.abs(local.dot(up))/vertical));
  }
  return {target,direction,distance};
}
