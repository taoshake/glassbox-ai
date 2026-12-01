import { Html, Line } from '@react-three/drei';
import { useFrame } from '@react-three/fiber';
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Color, InstancedMesh, Object3D } from 'three';
import type { OpRecord, TraceSummary } from '../../types/api';
import { exactScalar } from '../common/ScalarFormat';
import { describeSweep, type SweepDescription } from './sweepMath';
import { readSweep, type SweepPlane as Plane, type SweepPlanes } from './sweepPlanes';
import styles from './MatMulSweep.module.css';

export { pickSweepOp } from './sweepMath';

type Point = [number, number, number];
type Face = 'left' | 'right' | 'output';

const extent = 4.2;
const wall = -2.35;
const colors = { left: '#7ef4e4', right: '#ffd18b', output: '#ebffff' };

function cellPosition(face: Face, plane: Plane, row: number, col: number): Point {
  const alongRow = ((row + 0.5) / plane.rows - 0.5) * extent;
  const alongCol = ((col + 0.5) / plane.cols - 0.5) * extent;
  if (face === 'left') return [wall, alongCol, alongRow];
  if (face === 'right') return [alongCol, alongRow, wall];
  return [alongCol, wall, alongRow];
}

function MatrixFace({ face, plane }: { face: Face; plane: Plane }) {
  const mesh = useRef<InstancedMesh>(null);
  useLayoutEffect(() => {
    const instances = mesh.current;
    if (!instances) return;
    let max = 0;
    for (const value of plane.values) if (Number.isFinite(value)) max = Math.max(max, Math.abs(value));
    const transform = new Object3D(), color = new Color();
    const neutral = new Color('#223445'), positive = new Color('#ef715c'), negative = new Color('#548ff7');
    const h = extent / plane.rows * 0.94, w = extent / plane.cols * 0.94;
    for (let index = 0; index < plane.values.length; index++) {
      const value = plane.values[index];
      const strength = max > 0 && Number.isFinite(value) ? Math.abs(value) / max : 0;
      const depth = 0.045 + 0.09 * strength;
      if (face === 'left') transform.scale.set(depth, w, h);
      else if (face === 'right') transform.scale.set(w, h, depth);
      else transform.scale.set(w, depth, h);
      transform.position.set(...cellPosition(face, plane, Math.floor(index / plane.cols), index % plane.cols));
      transform.updateMatrix();
      instances.setMatrixAt(index, transform.matrix);
      if (Number.isFinite(value)) color.copy(neutral).lerp(value < 0 ? negative : positive, strength);
      else color.set(Number.isNaN(value) ? '#ffff00' : value > 0 ? '#ff00ff' : '#52147a');
      instances.setColorAt(index, color);
    }
    instances.instanceMatrix.needsUpdate = true;
    if (instances.instanceColor) instances.instanceColor.needsUpdate = true;
    instances.computeBoundingSphere();
  }, [face, plane]);
  return (
    <instancedMesh ref={mesh} args={[undefined, undefined, plane.values.length]}>
      <boxGeometry />
      <meshBasicMaterial toneMapped={false} />
    </instancedMesh>
  );
}

function MatrixLabel({ position, children }: { position: Point; children: ReactNode }) {
  return <Html position={position} center zIndexRange={[2, 1]} style={{ pointerEvents: 'none' }}>
    <span className={styles.label}>{children}</span>
  </Html>;
}

function ScreenReadout({ children }: { children: ReactNode }) {
  return <Html fullscreen calculatePosition={(_obj, _camera, size) => [size.width / 2, size.height / 2]} zIndexRange={[4, 4]}
    style={{ pointerEvents: 'none', display: 'flex', alignItems: 'flex-end' }}>
    <div className={styles.readout}>{children}</div>
  </Html>;
}

function Beams({ left, right, output, join }: { left: Point; right: Point; output: Point; join: Point }) {
  return <>
    <Line points={[left, join, output]} color={colors.left} lineWidth={7} transparent opacity={0.15} depthWrite={false} />
    <Line points={[right, join]} color={colors.right} lineWidth={7} transparent opacity={0.15} depthWrite={false} />
    <Line points={[left, join]} color={colors.left} lineWidth={1.8} />
    <Line points={[right, join]} color={colors.right} lineWidth={1.8} />
    <Line points={[join, output]} color={colors.output} lineWidth={2} />
    {([left, right, output] as Point[]).map((point, index) => <mesh position={point} key={index}>
      <sphereGeometry args={[0.105, 12, 8]} />
      <meshBasicMaterial color={[colors.left, colors.right, colors.output][index]} toneMapped={false} />
    </mesh>)}
  </>;
}

function SweepAnimation({ planes, spec, head, selectHead }: {
  planes: SweepPlanes; spec: SweepDescription; head: number; selectHead: (head: number) => void;
}) {
  const [tick, setTick] = useState(0);
  const [paused, setPaused] = useState(false);
  const elapsed = useRef(0);
  const { left, right, output } = planes;
  const period = output.rows * output.cols * left.cols;
  useFrame((_state, delta) => {
    if (paused) return;
    elapsed.current += delta;
    if (elapsed.current >= 0.32) {
      elapsed.current = 0;
      setTick(previous => (previous + 1) % period);
    }
  });
  const k = tick % left.cols, cell = Math.floor(tick / left.cols);
  const i = Math.floor(cell / output.cols), j = cell % output.cols;
  const a = cellPosition('left', left, i, k), b = cellPosition('right', right, k, j);
  const y = cellPosition('output', output, i, j);
  const join: Point = [y[0], a[1], y[2]];
  const [leftName, rightName, outputName] = spec.labels;
  const prefix = spec.output.shape.length === 3 ? [head] : [];
  const readout = (label: string, plane: Plane, r: number, c: number) =>
    `${label}[${[...prefix, r * plane.rowStep, c * plane.colStep].join(', ')}] = ${exactScalar(plane.values[r * plane.cols + c])}`;
  return <>
    <MatrixFace face="left" plane={left} />
    <MatrixFace face="right" plane={right} />
    <MatrixFace face="output" plane={output} />
    <MatrixLabel position={[wall, 2.45, 0]}>输入 {leftName} · {spec.m} × {spec.k}</MatrixLabel>
    <MatrixLabel position={[0.5, 2.45, wall]}>{spec.right.role === 'parameter' ? '权重' : '输入'} {rightName} · {spec.k} × {spec.n}</MatrixLabel>
    <MatrixLabel position={[1, wall, 2.6]}>输出 {outputName} · {spec.m} × {spec.n}</MatrixLabel>
    <Line points={[[wall + 0.08, -extent / 2, a[2]], [wall + 0.08, extent / 2, a[2]]]} color={colors.left} lineWidth={2} transparent opacity={0.65} />
    <Line points={[[b[0], -extent / 2, wall + 0.08], [b[0], extent / 2, wall + 0.08]]} color={colors.right} lineWidth={2} transparent opacity={0.65} />
    <Beams left={a} right={b} output={y} join={join} />
    <ScreenReadout>
      <div className={styles.tools}>
        <strong>单元格读数</strong>
        <button type="button" onClick={() => setPaused(!paused)}>{paused ? '继续扫掠' : '暂停扫掠'}</button>
        {spec.heads > 1 && <label>注意力头 <input type="number" min={0} max={spec.heads - 1} value={head}
          onChange={event => { const value = event.currentTarget.valueAsNumber; if (Number.isInteger(value) && value >= 0 && value < spec.heads) selectHead(value); }} /></label>}
      </div>
      <code>{readout(leftName, left, i, k)}</code>
      <code>{readout(rightName, right, k, j)}</code>
      <code>{readout(outputName, output, i, j)}</code>
      <small>行、内积、列的取样步长 · {left.rowStep} / {left.colStep} / {output.colStep}</small>
    </ScreenReadout>
  </>;
}

function SweepSlice({ spec, head, selectHead }: { spec: SweepDescription; head: number; selectHead: (head: number) => void }) {
  const [planes, setPlanes] = useState<SweepPlanes | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    readSweep(spec, head, controller.signal).then(data => {
      if (!controller.signal.aborted) setPlanes(data);
    }).catch(reason => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : '矩阵切片读取失败');
    });
    return () => controller.abort();
  }, [spec, head, attempt]);
  if (error) return <ScreenReadout><span role="alert">{error}</span> <button onClick={() => { setError(''); setAttempt(attempt + 1); }}>重试读取</button></ScreenReadout>;
  if (!planes) return <ScreenReadout><span role="status">正在读取矩阵切片…</span></ScreenReadout>;
  return <SweepAnimation spec={spec} planes={planes} head={head} selectHead={selectHead} />;
}

export function MatMulSweep({ trace, op }: { trace: TraceSummary; op: OpRecord }) {
  const spec = useMemo(() => describeSweep(trace, op), [trace, op]);
  const [selectedHead, selectHead] = useState(0);
  if (!spec) return <ScreenReadout>当前算子缺少矩阵乘法所需的张量。</ScreenReadout>;
  const head = Math.min(selectedHead, spec.heads - 1);
  return <SweepSlice key={`${trace.trace_id}/${op.op_id}/${head}`} spec={spec} head={head} selectHead={selectHead} />;
}
