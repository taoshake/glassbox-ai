import { useLayoutEffect, useMemo, useRef } from 'react';
import { useThree, type ThreeEvent } from '@react-three/fiber';
import { Color, DataTexture, DoubleSide, InstancedMesh, NearestFilter, Object3D, RGBAFormat, SRGBColorSpace } from 'three';
import { cellBuckets, cellCenter, signedHeight, type PlotLayout, type WorldPoint } from './replayGeometry';

export function makeMaskTexture() {
  const size = 32, pixels = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const ink = ((x + y) % 12) < 5;
    pixels.set(ink ? [85, 58, 132, 255] : [202, 187, 226, 255], 4 * (y * size + x));
  }
  const texture = new DataTexture(pixels, size, size, RGBAFormat);
  texture.colorSpace = SRGBColorSpace;
  texture.magFilter = texture.minFilter = NearestFilter;
  texture.needsUpdate = true;
  return texture;
}

export function Wires({points, color, opacity = 1}: {points: WorldPoint[]; color: string; opacity?: number}) {
  const positions = useMemo(() => new Float32Array(points.flat()), [points]);
  if (!positions.length) return null;
  return <lineSegments>
    <bufferGeometry><bufferAttribute attach="attributes-position" args={[positions, 3]}/></bufferGeometry>
    <lineBasicMaterial color={color} transparent={opacity < 1} opacity={opacity} depthWrite={false}/>
  </lineSegments>;
}

function outline(x: number, y: number, z: number, width: number, depth: number): WorldPoint[] {
  const a: WorldPoint = [x-width/2,y,z-depth/2], b: WorldPoint = [x+width/2,y,z-depth/2];
  const c: WorldPoint = [x+width/2,y,z+depth/2], d: WorldPoint = [x-width/2,y,z+depth/2];
  return [a,b,b,c,c,d,d,a];
}

interface BarProps {
  plot: PlotLayout;
  rows: number;
  cols: number;
  values: Float32Array;
  domain: number;
  selectedRow: number;
  selectedCol: number;
  mark?: 'row' | 'column' | 'cell';
  highlights: number[];
  probability: boolean;
  categorical: boolean;
  mask: DataTexture;
  onPick: (index: number) => void;
  onHover: (index: number | null) => void;
}

function Instances({bucket, indices, plot, rows, cols, values, domain, probability, categorical, mask, onPick, onHover}:
  BarProps & {bucket: 'finite'|'masked'|'special'; indices: number[]}) {
  const mesh = useRef<InstancedMesh>(null);
  const invalidate = useThree(state => state.invalidate);
  useLayoutEffect(() => {
    if (!mesh.current) return;
    const transform = new Object3D(), color = new Color();
    const zero = new Color('#dad5e3'), positive = new Color(probability ? '#5d4cd7' : '#7654c6'), negative = new Color('#df8656');
    indices.forEach((flat, instance) => {
      const row = Math.floor(flat/cols), col = flat%cols, value = values[flat];
      const height = categorical ? 0 : signedHeight(value, domain);
      const [x,,z] = cellCenter(plot, row, col, rows, cols);
      transform.position.set(x, height/2, z);
      // A zero/mask has a pickable surface on the zero plane; its thickness
      // is independent of the numeric vertical axis.
      transform.scale.set(plot.width / cols * .88, height === 0 ? .018 : Math.abs(height), plot.depth / rows * .88);
      transform.updateMatrix();
      mesh.current!.setMatrixAt(instance, transform.matrix);
      if (bucket === 'masked') color.set('#ffffff');
      else if (bucket === 'special') color.set(Number.isNaN(value) ? '#f8d544' : '#e855c4');
      else if (categorical) color.set('#91a4c6');
      else color.copy(zero).lerp(value < 0 ? negative : positive, Math.min(1, domain ? Math.abs(value) / domain : 0));
      mesh.current!.setColorAt(instance, color);
    });
    mesh.current.instanceMatrix.needsUpdate = true;
    if (mesh.current.instanceColor) mesh.current.instanceColor.needsUpdate = true;
    mesh.current.computeBoundingBox();
    mesh.current.computeBoundingSphere();
    invalidate();
  }, [indices, plot, rows, cols, values, domain, probability, categorical, bucket, invalidate]);

  function picked(event: ThreeEvent<MouseEvent | PointerEvent>, action: (index: number) => void) {
    if (event.instanceId === undefined) return;
    event.stopPropagation();
    action(indices[event.instanceId]);
  }
  return <instancedMesh ref={mesh} args={[undefined, undefined, indices.length]}
    onClick={event => { if (event.delta < 5) picked(event, onPick); }}
    onPointerMove={event => picked(event, onHover)} onPointerOut={() => onHover(null)}>
    <boxGeometry />
    <meshStandardMaterial map={bucket === 'masked' ? mask : null} roughness={.76} metalness={.02}/>
  </instancedMesh>;
}

export function ReplayBars(props: BarProps) {
  const {values, plot, rows, cols, selectedRow, selectedCol, domain, mark, highlights, categorical} = props;
  const buckets = useMemo(() => cellBuckets(values), [values]);
  const base = useMemo(() => {
    const lines = outline(plot.x,0,plot.z,plot.width,plot.depth);
    for (let r = 1; r < rows; r++) {
      const z = plot.z + (r/rows - .5)*plot.depth;
      lines.push([plot.x-plot.width/2,0,z],[plot.x+plot.width/2,0,z]);
    }
    for (let c = 1; c < cols; c++) {
      const x = plot.x + (c/cols - .5)*plot.width;
      lines.push([x,0,plot.z-plot.depth/2],[x,0,plot.z+plot.depth/2]);
    }
    return lines;
  }, [plot, rows, cols]);
  const marks: WorldPoint[] = [];
  if (selectedRow >= 0 && selectedRow < rows) {
    const [, , z] = cellCenter(plot,selectedRow,0,rows,cols);
    if (mark === 'row') marks.push(...outline(plot.x,.015,z,plot.width,plot.depth/rows));
    if (selectedCol >= 0 && selectedCol < cols) {
      const [x] = cellCenter(plot,selectedRow,selectedCol,rows,cols);
      if (mark === 'column') marks.push(...outline(x,.015,plot.z,plot.width/cols,plot.depth));
      const height = categorical ? 0 : signedHeight(values[selectedRow*cols+selectedCol],domain);
      marks.push(...outline(x,height+(height < 0 ? -.019 : .019),z,plot.width/cols*.95,plot.depth/rows*.95));
      marks.push(...outline(x,.024,z,plot.width/cols*.95,plot.depth/rows*.95));
      for (const sx of [-1,1]) for (const sz of [-1,1]) {
        const cx=x+sx*plot.width/cols*.475, cz=z+sz*plot.depth/rows*.475;
        marks.push([cx,.024,cz],[cx,height,cz]);
      }
    }
  }
  const emphasis: WorldPoint[] = [];
  for (const index of highlights) {
    const [x,,z] = cellCenter(plot, Math.floor(index/cols), index%cols, rows, cols);
    const height = categorical ? 0 : signedHeight(values[index],domain);
    emphasis.push(...outline(x,height+(height < 0 ? -.025 : .025),z,plot.width/cols,plot.depth/rows));
  }
  return <>
    <mesh position={[plot.x,-.002,plot.z]} rotation={[-Math.PI/2,0,0]}>
      <planeGeometry args={[plot.width,plot.depth]}/>
      <meshBasicMaterial color="#c6c0de" transparent opacity={.19} depthWrite={false} side={DoubleSide}/>
    </mesh>
    <Wires points={base} color="#a8a4b8" opacity={.7}/>
    {buckets.finite.length > 0 && <Instances {...props} indices={buckets.finite} bucket="finite"/>}
    {buckets.masked.length > 0 && <Instances {...props} indices={buckets.masked} bucket="masked"/>}
    {buckets.otherSpecial.length > 0 && <Instances {...props} indices={buckets.otherSpecial} bucket="special"/>}
    <Wires points={marks} color="#57369d"/>
    <Wires points={emphasis} color="#b07809"/>
  </>;
}
