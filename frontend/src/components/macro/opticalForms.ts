import {
  BoxGeometry, BufferGeometry, CylinderGeometry, Euler, ExtrudeGeometry, LatheGeometry, Matrix4,
  OctahedronGeometry, Path, Quaternion, Shape, TorusGeometry, Vector2, Vector3,
} from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import type { Point3 } from './cityLayout';
import type { StructureKind } from './structureTypes';

// Each finish is baked into one mesh per part. A second head or layer using the
// same role reuses those geometries. Component dimensions never encode weights.
export type Finish = 'body' | 'metal' | 'ivory' | 'brass' | 'optic' | 'ink';
type Section = { finish: Finish; geometry: BufferGeometry };
const quarterTurn = Math.PI / 2;
const origin: Point3 = [0, 0, 0];
const unit: Point3 = [1, 1, 1];

function polygon(points: number[][]) {
  const shape = new Shape();
  points.forEach(([x, y], i) => i ? shape.lineTo(x, y) : shape.moveTo(x, y));
  shape.closePath();
  return shape;
}

export function plateProfile(width: number, depth: number, cut: number) {
  const x = width / 2, y = depth / 2, r = Math.min(cut, x * .68, y * .68);
  return polygon([[-x+r,-y],[x-r,-y],[x,-y+r],[x,y-r],[x-r,y],[-x+r,y],[-x,y-r],[-x,-y+r]]);
}

function outline(shape: Shape, thickness: number, bevel: number) {
  const g = new ExtrudeGeometry(shape, { depth: thickness, bevelEnabled: true,
    bevelThickness: bevel, bevelSize: bevel, bevelSegments: 2, curveSegments: 16 });
  return g.translate(0, 0, -thickness/2);
}

// Annular lens mounts live in the XY plane, so the opening remains a real hole.
function mount(outer: number, inner: number, thick: number, sides = 32) {
  const rim = polygon(Array.from({length:sides}, (_,i) => [
    outer*Math.cos((i+.5)*2*Math.PI/sides), outer*Math.sin((i+.5)*2*Math.PI/sides)]));
  const hole = new Path();
  hole.absarc(0, 0, inner, 0, 2*Math.PI, true);
  rim.holes.push(hole);
  return outline(rim, thick, Math.min(.012, thick/4, (outer-inner)/5));
}

function turned(profile: number[][], sectors = 28) {
  return new LatheGeometry(profile.map(([radius,height]) => new Vector2(radius,height)), sectors);
}

function lens(radius: number, rise: number) {
  return turned([[0,-rise*.7],[radius*.67,-rise*.49],[radius*.94,-rise*.23],[radius,0],
    [radius*.93,rise*.4],[radius*.65,rise*.8],[0,rise]]);
}

function box(x: number, y: number, z: number) { return new BoxGeometry(x,y,z); }
function drum(top: number, bottom: number, height: number, sides = 28) {
  return new CylinderGeometry(top,bottom,height,sides);
}
function torus(r: number, tube: number) { return new TorusGeometry(r,tube,6,32); }
function sheet(w: number, d: number, h: number, cut = .07) {
  return outline(plateProfile(w,d,cut),h,Math.min(.012,h/4)).rotateX(-quarterTurn);
}

class Form {
  private pieces = new Map<Finish, BufferGeometry[]>();

  add(finish: Finish, g: BufferGeometry, at: Point3 = origin, rot: Point3 = origin, scale: Point3 = unit) {
    const quaternion = new Quaternion().setFromEuler(new Euler(...rot));
    g.applyMatrix4(new Matrix4().compose(new Vector3(...at),quaternion,new Vector3(...scale)));
    this.include(finish, g);
  }

  // Link ends are physical junctions on the same component, in local coordinates.
  rod(finish: Finish, a: Point3, b: Point3, radius: number, sides = 8) {
    const start=new Vector3(...a), end=new Vector3(...b), delta=end.clone().sub(start);
    const g=drum(radius,radius,delta.length(),sides);
    g.applyQuaternion(new Quaternion().setFromUnitVectors(new Vector3(0,1,0),delta.normalize()));
    const center=start.lerp(end,.5);
    g.translate(center.x,center.y,center.z);
    this.include(finish,g);
  }

  private include(finish: Finish, geometry: BufferGeometry) {
    const list=this.pieces.get(finish) ?? [];
    const flat=geometry.index ? geometry.toNonIndexed() : geometry;
    // The sketches use vertex normals and lighting; they have no textures.
    flat.deleteAttribute('uv');
    list.push(flat);
    if(flat!==geometry) geometry.dispose();
    this.pieces.set(finish,list);
  }

  bake(): Section[] {
    return Array.from(this.pieces, ([finish,pieces]) => {
      const geometry=mergeGeometries(pieces)!;
      pieces.forEach(piece=>piece.dispose());
      return {finish,geometry};
    });
  }
}

function slideRack(f: Form) {
  // The open binding and etched grid make a lookup table legible at a distance.
  // The fixed number of leaves is a drawing motif, not the vocabulary size.
  const sheets=4;
  for(let i=0;i<sheets;i++){
    const x=(i-1.5)*.045, y=-.22+i*.105;
    f.add(i===sheets-1?'body':i%2?'metal':'ivory',sheet(.94,.71,.043),[x,y,0]);
  }
  function face(x:number,z:number): Point3 {return [.0675+x,.132,z];}
  for(const z of [-.18,0,.18]) f.rod('ivory',face(-.37,z),face(.38,z),.008);
  for(const x of [-.19,0,.19]) f.rod('ivory',face(x,-.27),face(x,.27),.008);
  f.add('brass',box(.055,.038,.65),face(-.33,0));
}

function vocabulary(f: Form) {
  // Standing cards open about the binding, revealing several parallel output
  // columns. Their front piece is ruled; the embedding rack lies flat.
  const front:Point3=[.13,.05,.133];
  const frontRot:Point3=[.90,0,.31];
  f.add('metal',sheet(.84,.45,.09),[0,-.28,.016]);
  f.add('metal',sheet(.54,.76,.048),[-.215,.052,-.124],[1.16,0,-.44]);
  f.add('brass',sheet(.55,.79,.042),[-.093,.070,-.042],[1.08,0,-.22]);
  f.add('ivory',sheet(.56,.79,.040),[.020,.062,.044],[.99,0,.044]);
  f.add('body',sheet(.58,.78,.036),front,frontRot);
  const rotation=new Euler(...frontRot);
  const onFace=(x:number,z:number):Point3 =>
    new Vector3(x,.033,z).applyEuler(rotation).add(new Vector3(...front)).toArray() as Point3;
  for(const x of [-.115,.028,.171]) f.rod('ivory',onFace(x,-.303),onFace(x,.279),.010);
  for(const z of [-.16,.06]) f.rod('ivory',onFace(-.217,z),onFace(.217,z),.008);
}

function aperture(f: Form, target=false) {
  f.add('body',mount(.443,.244,.13,8),[0,.075,0],[0,-.23,0]);
  f.add('metal',mount(.355,.238,.034),[-.021,.075,.09],[0,-.23,0]);
  f.add('brass',torus(.274,.018),[-.033,.075,.13],[0,-.23,0]);
  f.add('metal',sheet(.58,.47,.07),[0,-.27,0]);
  if(target) {
    f.rod('brass',[-.24,.075,.14],[.24,.075,.14],.017);
    f.rod('brass',[0,-.17,.14],[0,.32,.14],.017);
    f.add('ivory',new OctahedronGeometry(.07),[0,.075,.14]);
  } else {
    // Three identical iris leaves define the aperture, each rotated about its centre.
    for(let i=0;i<3;i++) {
      const a=i*2*Math.PI/3;
      const blade=outline(polygon([[.155,-.143],[.257,-.065],[.207,.105],[.133,.171]]),.023,.006);
      blade.rotateZ(a);
      f.add('body',blade,[-.035,.075,.14],[0,-.23,0]);
    }
  }
}

function projection(f: Form, kind: 'query'|'key'|'value') {
  f.add('metal',sheet(.71,.48,.073),[0,-.265,0]);
  if(kind==='query') {
    f.add('body',mount(.423,.31,.095,12),[0,.06,0],[0,-.27,0]);
    const glass=lens(.32,.12).rotateX(quarterTurn);
    f.add('optic',glass,[0,.06,0],[0,-.27,0]);
    f.add('brass',torus(.33,.018),[-.019,.06,.069],[0,-.27,0]);
  } else if(kind==='key') {
    // A slotted optical comb shares the Q/V mount, but reads in silhouette.
    f.add('body',sheet(.72,.15,.09),[0,-.16,.01]);
    for(const x of [-.24,0,.24]) {
      f.add('body',outline(plateProfile(.121,.54,.035),.10,.012),[x,.096,0],[0,-.22,-.13]);
      f.add('brass',sheet(.11,.112,.022),[x+.03,.367,0],[0,0,-.13]);
    }
  } else {
    const prism=outline(polygon([[-.39,-.223],[.34,-.223],[.12,.379]]),.38,.021);
    f.add('optic',prism,[0,.013,0],[0,-.30,0]);
    f.add('body',sheet(.74,.46,.075),[0,-.178,0]);
    f.rod('brass',[.16,.38,-.151],[.046,.38,.217],.023);
  }
}

function head(f: Form) {
  // The stationary socket holds a wider, tilted optical barrel. Engraved
  // rings and the dark pupil remain readable when the carriage is closed.
  f.add('ink',drum(.29,.37,.093),[0,-.213,0]);
  f.add('body',turned([[0,-.20],[.29,-.20],[.345,-.158],[.345,-.115],[.4,-.087],[.40,-.024],
    [.366,.015],[.366,.125],[.32,.16],[0,.16]]),[0,0,0],[.32,0,0]);
  f.add('brass',torus(.34,.018),[0,.121,.04],[-quarterTurn+.32,0,0]);
  f.add('ink',drum(.305,.325,.036),[0,.157,.052],[.32,0,0]);
  f.add('optic',lens(.275,.15),[0,.18,.060],[.32,0,0]);
  f.add('ink',drum(.145,.17,.041),[0,.296,.098],[.32,0,0]);
  f.add('optic',lens(.109,.032),[0,.322,.107],[.32,0,0]);
}

function branch(f: Form, diverge: boolean) {
  const sign=diverge?1:-1;
  const a: Point3=[-.4*sign,-.10,0], joint: Point3=[-.04*sign,.01,0];
  f.rod('body',a,joint,.079,12);
  for(const z of [-.26,.26]) {
    const b: Point3=[.33*sign,.13,z];
    f.rod('body',joint,b,.072,12);
    f.rod('brass',b,[.43*sign,.15,z],.085,12);
  }
  f.add('optic',new OctahedronGeometry(.148),joint);
}

function gate(f: Form) {
  // Frame with two opposed shutter blades, leaving an actual slot between them.
  f.add('body',mount(.421,.276,.119,6),[0,.055,0]);
  const blade=()=>outline(polygon([[-.213,-.172],[.157,-.16],[-.043,.17]]),.055,.009);
  f.add('brass',blade(),[-.034,.024,.063]);
  f.add('ivory',blade(),[.034,.087,.063],[0,0,Math.PI]);
  f.add('metal',sheet(.61,.39,.075),[0,-.255,0]);
}

function taper(f: Form, release: boolean) {
  // One flared body identifies the two inverse projection roles.
  const rot:Point3=[0,0,release?quarterTurn:-quarterTurn];
  const cone=drum(.165,.35,.66,4);
  cone.rotateY(Math.PI/4);
  f.add('body',cone,[0,-.01,0],rot);
  const lip=drum(.376,.376,.046,4);
  lip.rotateY(Math.PI/4);
  f.add('brass',lip,[release?.336:-.336,-.01,0],rot);
  f.add('metal',sheet(.56,.39,.088),[0,-.26,0]);
}

function junction(f: Form, multiply: boolean) {
  const corners=multiply?4:8, angle=multiply?0:Math.PI/8;
  f.add('metal',drum(.32,.37,.117,corners),[0,-.142,0],[0,angle,0]);
  f.add('body',drum(.453,.39,.18,corners),[0,-.01,0],[0,angle,0]);
  if(multiply) {
    for(const a of [-Math.PI/4,Math.PI/4]) f.add('ivory',sheet(.55,.095,.035,.025),[0,.104,0],[0,a,0]);
  } else {
    for(const a of [0,quarterTurn]) f.add('ivory',sheet(.52,.092,.035,.025),[0,.106,0],[0,a,0]);
    f.rod('brass',[-.35,-.085,-.24],[0,-.085,-.39],.042);
    f.rod('brass',[0,-.085,-.39],[.32,-.085,-.16],.042);
  }
}

function cartridge(f: Form) {
  f.add('body',turned([[0,-.25],[.29,-.25],[.375,-.18],[.375,.14],[.31,.21],[0,.21]],6));
  f.add('metal',drum(.348,.348,.055,6),[0,-.101,0]);
  f.add('ivory',sheet(.33,.213,.038),[0,.217,0]);
  f.rod('brass',[-.119,.252,0],[-.119,.318,0],.028);
  f.rod('brass',[-.119,.318,0],[.119,.318,0],.028);
  f.rod('brass',[.119,.318,0],[.119,.252,0],.028);
}

function sampling(f: Form) {
  // One picked gem above an open crown, rather than an array of invented candidates.
  f.add('body',drum(.40,.24,.14,8),[0,-.18,0]);
  for(let i=0;i<3;i++) {
    const a=(i/3)*2*Math.PI, x=Math.cos(a),z=Math.sin(a);
    f.rod('brass',[.28*x,-.14,.28*z],[.31*x,.09,.31*z],.033);
  }
  f.add('optic',new OctahedronGeometry(.258),[0,.15,0],[.04,.39,.09]);
}

function loss(f: Form) {
  f.add('body',outline(polygon([[-.22,-.26],[.22,-.26],[0,.035]]),.27,.014));
  f.rod('brass',[0,-.009,0],[0,.278,0],.037);
  f.rod('body',[-.41,.218,0],[.41,.218,0],.041);
  for(const x of [-.36,.36]) {
    f.rod('brass',[x,.226,0],[x,.033,0],.014);
    f.add('body',drum(.14,.073,.065),[x,.014,0]);
  }
}

function adjuster(f: Form) {
  f.add('body',sheet(.88,.51,.112),[0,-.212,0]);
  for(const x of [-.19,.30]) f.add('body',box(.104,.33,.32),[x,-.034,0]);
  f.rod('brass',[-.415,.101,0],[.451,.101,0],.057,14);
  f.add('metal',mount(.243,.052,.08,12),[-.326,.101,0],[0,quarterTurn-.25,0]);
  for(const x of [-.04,.066,.172]) f.add('ivory',torus(.071,.018),[x,.101,0],[0,quarterTurn,0]);
}

function reel(f: Form, second: boolean) {
  // The optimizer maintains two statistics. A paired centre band distinguishes
  // the second moment without encoding the value, sign or size of either one.
  const axis:Point3=[quarterTurn,0,0];
  f.add('body',drum(.18,.18,.29),origin,axis);
  for(const z of [-.165,.165]) {
    f.add('body',mount(.35,.135,.049,16),[0,0,z]);
    for(const a of [0,Math.PI/3,-Math.PI/3]) f.add('brass',box(.50,.023,.025),[0,0,z+.031],[0,0,a]);
  }
  for(const z of second?[-.064,.064]:[0]) f.add('ivory',torus(.192,.031),[0,0,z]);
  f.add('ink',drum(.085,.085,.52),origin,axis);
}

function returnArrow(f: Form) {
  const a=outline(polygon([[-.46,0],[-.057,-.26],[-.057,-.11],[.39,-.11],[.39,.11],[-.057,.11],[-.057,.26]]),.12,.016);
  f.add('body',a,[0,.008,0],[-.71,0,0]);
  for(const x of [.17,.29]) f.add('ivory',box(.028,.164,.145),[x,.013,.035],[-.71,0,0]);
}

function positionEncoder(f: Form) {
  for(const [x,angle] of [[-.20,-.38],[.14,.38]]) {
    f.add('body',mount(.30,.19,.063,24),[x,0,0],[0,-.46,angle]);
    f.add('brass',box(.032,.36,.045),[x,0,.057],[0,-.46,angle]);
  }
}

const cache=new Map<string,Section[]>();
export function opticalForm(kind:StructureKind, partId?:string) {
  const role=partId?.endsWith('/position')?'position':kind==='moment' && partId?.endsWith('/second')?'secondMoment':kind;
  const existing=cache.get(role);
  if(existing) return existing;
  const f=new Form();
  switch(role) {
    case 'embedding': case 'weight': slideRack(f); break;
    case 'vocabulary': vocabulary(f); break;
    case 'query': case 'key': case 'value': projection(f,role); break;
    case 'inputNorm': case 'postNorm': case 'finalNorm': aperture(f); break;
    case 'head': head(f); break;
    case 'router': branch(f,true); break;
    case 'attentionOutput': case 'combine': branch(f,false); break;
    case 'up': case 'down': taper(f,role==='up'); break;
    case 'gate': gate(f); break;
    case 'residual': case 'mix': junction(f,role==='mix'); break;
    case 'expert': cartridge(f); break;
    case 'sampling': sampling(f); break;
    case 'loss': loss(f); break;
    case 'optimizer': adjuster(f); break;
    case 'target': aperture(f,true); break;
    case 'gradient': returnArrow(f); break;
    case 'moment': case 'secondMoment': reel(f,role==='secondMoment'); break;
    case 'position': positionEncoder(f); break;
    default:
      f.add('body',sheet(.70,.55,.17),[0,-.061,0]);
      f.add('brass',sheet(.48,.1,.026),[0,.065,0]);
  }
  const result=f.bake();
  cache.set(role,result);
  return result;
}
