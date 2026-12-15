import { Line } from '@react-three/drei';
import { useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Color, InstancedMesh, Object3D } from 'three';
import type { OpRecord, TraceSummary } from '../../types/api';
import { exactScalar } from '../common/ScalarFormat';
import { describeSweep, type SweepDescription } from './sweepMath';
import { readSweep, type SweepPlane as Plane, type SweepPlanes } from './sweepPlanes';
import type { SceneLabel } from './SceneLabels';
import styles from './MatMulSweep.module.css';

export { pickSweepOp } from './sweepMath';

type Point = [number, number, number];
type Face = 'left' | 'right' | 'output';
type RenderScene = (content: ReactNode, labels: SceneLabel[]) => ReactNode;

const extent = 4.2;
const wall = -2.35;
const colors = { left: '#7251c9', right: '#b76b20', output: '#a03f61' };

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

interface SweepProps {
  spec: SweepDescription; head: number; selectHead: (head: number) => void;
  paused: boolean; setPaused:(paused:boolean)=>void;
  renderScene: RenderScene;
}

function SweepAnimation({ planes, spec, head, selectHead, renderScene, paused, setPaused }: SweepProps & {planes:SweepPlanes}) {
  const [tick, setTick] = useState(0);
  const { left, right, output } = planes;
  const period = output.rows * output.cols * left.cols;
  useEffect(() => {
    if (paused) return;
    const timer = window.setInterval(() => setTick(previous => (previous + 1) % period), 320);
    return () => window.clearInterval(timer);
  }, [paused, period]);
  const k = tick % left.cols, cell = Math.floor(tick / left.cols);
  const i = Math.floor(cell / output.cols), j = cell % output.cols;
  const a = cellPosition('left', left, i, k), b = cellPosition('right', right, k, j);
  const y = cellPosition('output', output, i, j);
  const join: Point = [y[0], a[1], y[2]];
  const [leftName, rightName, outputName] = spec.labels;
  const prefix = spec.output.shape.length === 3 ? [head] : [];
  const readout = (label: string, plane: Plane, r: number, c: number) =>
    `${label}[${[...prefix, r * plane.rowStep, c * plane.colStep].join(', ')}] = ${exactScalar(plane.values[r * plane.cols + c])}`;
  const labels: SceneLabel[] = [
    {id: 'left', position: [wall, 2.45, 0], text: `输入 ${leftName} · ${spec.m} × ${spec.k}`},
    {id: 'right', position: [0.5, 2.45, wall], text: `${spec.right.role === 'parameter' ? '权重' : '输入'} ${rightName} · ${spec.k} × ${spec.n}`},
    {id: 'out', position: [1, wall, 2.6], text: `输出 ${outputName} · ${spec.m} × ${spec.n}`},
  ];
  const scene = <>
    <MatrixFace face="left" plane={left} />
    <MatrixFace face="right" plane={right} />
    <MatrixFace face="output" plane={output} />
    <Line points={[[wall + 0.08, -extent / 2, a[2]], [wall + 0.08, extent / 2, a[2]]]} color={colors.left} lineWidth={2} transparent opacity={0.65} />
    <Line points={[[b[0], -extent / 2, wall + 0.08], [b[0], extent / 2, wall + 0.08]]} color={colors.right} lineWidth={2} transparent opacity={0.65} />
    <Beams left={a} right={b} output={y} join={join} />
  </>;
  return <>{renderScene(scene, labels)}
    <div className={styles.readout}>
      <div className={styles.tools}>
        <strong>单元格读数</strong>
        <button type="button" onClick={() => setPaused(!paused)}>{paused ? '继续扫掠' : '暂停扫掠'}</button>
        {spec.heads > 1 && <label>注意力头 <input type="number" min={1} max={spec.heads} value={head+1}
          onChange={event => { const value = event.currentTarget.valueAsNumber-1; if (Number.isInteger(value) && value >= 0 && value < spec.heads) selectHead(value); }} /></label>}
      </div>
      <code>{readout(leftName, left, i, k)}</code>
      <code>{readout(rightName, right, k, j)}</code>
      <code>{readout(outputName, output, i, j)}</code>
      <small>每个输出要把 {spec.k} 对数字相乘再相加。光束依次指向其中 {left.cols} 对，输出格显示完整运算的结果。原始坐标从 0 开始。</small>
      <small>行、内积、列的取样步长 · {left.rowStep} / {left.colStep} / {output.colStep}</small>
    </div>
  </>;
}

function SweepSlice(props: SweepProps) {
  const {spec, head} = props;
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
  if (error) return <div className={styles.readout}><span role="alert">{error}</span> <button onClick={() => { setError(''); setAttempt(attempt + 1); }}>重试读取</button></div>;
  if (!planes) return <p role="status" className={styles.readout}>正在读取矩阵切片…</p>;
  return <SweepAnimation {...props} planes={planes} />;
}

export function MatMulSweep({ trace, op, renderScene }: { trace: TraceSummary; op: OpRecord; renderScene: RenderScene }) {
  const spec = useMemo(() => describeSweep(trace, op), [trace, op]);
  const [selectedHead, selectHead] = useState(0);
  const [paused,setPaused] = useState(false);
  if (!spec) return <p className={styles.readout}>当前算子缺少矩阵乘法所需的张量。</p>;
  const head = Math.min(selectedHead, spec.heads - 1);
  return <SweepSlice key={`${trace.trace_id}/${op.op_id}/${head}`} spec={spec} head={head} selectHead={selectHead}
    paused={paused} setPaused={setPaused} renderScene={renderScene} />;
}
