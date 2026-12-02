import { Component, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ComponentRef, type ReactNode } from 'react';
import { Canvas, useThree, type ThreeEvent } from '@react-three/fiber';
import { Edges, OrbitControls } from '@react-three/drei';
import { Box, Crosshair, Focus, Orbit, ScanLine } from 'lucide-react';
import { Color, InstancedMesh, Object3D, PerspectiveCamera, Vector3 } from 'three';
import { fetchPlane } from '../../api/client';
import type { TensorRef, TraceSummary } from '../../types/api';
import { exactScalar } from '../common/ScalarFormat';
import { buildCityLayout, type CityBlock, type Point3 } from './cityLayout';
import { MatMulSweep, pickSweepOp } from './MatMulSweep';
import { LabelProjector, SceneLabelOverlay, type SceneLabel } from './SceneLabels';
import styles from './TensorCity.module.css';

type Layout = ReturnType<typeof buildCityLayout>;
type Preset = 'overview' | 'track' | 'attention' | 'sweep';
type Select = (id: string, tensorId?: string) => void;
interface Props {
  trace: TraceSummary;
  selectedOpId: string | null;
  selectedTensorId?: string | null;
  onSelect: Select;
}
const palette: Record<CityBlock['kind'], string> = {
  embedding: '#8d87db', norm: '#ba9adc', projection: '#6697d0', attention: '#759bdc',
  feedforward: '#d78268', expert: '#d78b62', router: '#bd8bd2', residual: '#bbacff',
  lmHead: '#a5a3df', sampling: '#d5b16e', operator: '#9bacbc',
};

class CanvasBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}

function hasWebGL2() {
  if (typeof WebGL2RenderingContext === 'undefined') return false;
  try {
    const probe = document.createElement('canvas').getContext('webgl2');
    probe?.getExtension('WEBGL_lose_context')?.loseContext();
    return !!probe;
  } catch { return false; }
}

function ContextMonitor({ lost }: { lost: () => void }) {
  const canvas = useThree(state => state.gl.domElement);
  useEffect(() => {
    canvas.addEventListener('webglcontextlost', lost);
    return () => canvas.removeEventListener('webglcontextlost', lost);
  }, [canvas, lost]);
  return null;
}

function CameraRig({ center, radius, rotating, revision }: {
  center: Point3; radius: number; rotating: boolean; revision: number;
}) {
  const controls = useRef<ComponentRef<typeof OrbitControls>>(null);
  const { camera, size, invalidate } = useThree();
  const [x, y, z] = center;
  useLayoutEffect(() => {
    if (!(camera instanceof PerspectiveCamera)) return;
    const halfFov = camera.fov * Math.PI / 360;
    const halfAngle = Math.atan(Math.tan(halfFov) * Math.min(1, size.width / Math.max(1, size.height)));
    const distance = radius * 1.1 / Math.sin(halfAngle);
    const target = new Vector3(x, y, z);
    camera.position.copy(new Vector3(0.82, 0.9, 1).normalize().multiplyScalar(distance).add(target));
    camera.far = Math.max(1000, distance * 8);
    camera.updateProjectionMatrix();
    camera.lookAt(target);
    controls.current?.target.copy(target);
    controls.current?.update();
    invalidate();
  }, [camera, size.width, size.height, x, y, z, radius, revision, invalidate]);
  return <OrbitControls ref={controls} makeDefault enableDamping autoRotate={rotating} autoRotateSpeed={0.6}
    minDistance={0.55} maxPolarAngle={Math.PI * 0.87}/>;
}

function Buildings({ blocks, selected, cutaway, onSelect, onHover }: {
  blocks: CityBlock[]; selected?: CityBlock; cutaway: boolean; onSelect: Select;
  onHover: (block: CityBlock | null) => void;
}) {
  const mesh = useRef<InstancedMesh>(null);
  useLayoutEffect(() => {
    const body = mesh.current;
    if (!body) return;
    const transform = new Object3D(), color = new Color();
    blocks.forEach((block, index) => {
      transform.position.set(...block.position);
      transform.scale.set(...block.size);
      // Expose the selected head's interior slice while keeping a pickable foundation.
      if (cutaway && block === selected) {
        transform.position.y = 0.04;
        transform.scale.y = 0.08;
      }
      transform.updateMatrix();
      body.setMatrixAt(index, transform.matrix);
      body.setColorAt(index, color.set(palette[block.kind]));
    });
    body.instanceMatrix.needsUpdate = true;
    if (body.instanceColor) body.instanceColor.needsUpdate = true;
    body.computeBoundingSphere();
  }, [blocks, selected, cutaway]);
  const pick = (event: ThreeEvent<MouseEvent | PointerEvent>) =>
    event.instanceId === undefined ? undefined : blocks[event.instanceId];
  return <instancedMesh ref={mesh} args={[undefined, undefined, blocks.length]}
    onPointerMove={event => { const block = pick(event); if (block) { event.stopPropagation(); onHover(block); } }}
    onPointerOut={() => onHover(null)}
    onClick={event => { const block = pick(event); if (block && event.delta < 5) {
      event.stopPropagation(); onSelect(block.op.op_id, block.tensorId ?? undefined);
    } }}>
    <boxGeometry/><meshStandardMaterial roughness={0.55} metalness={0.18}/>
  </instancedMesh>;
}

interface Plane {
  values: Float32Array; step: number; rows: number; cols: number; fixed: number[]; vector: boolean;
}
function Surface({ block, plane, cutaway, level, onCell, onClick }: {
  block: CityBlock; plane: Plane; cutaway: boolean; level: number;
  onCell: (index: number | null) => void; onClick: () => void;
}) {
  const mesh = useRef<InstancedMesh>(null);
  useLayoutEffect(() => {
    const body = mesh.current;
    if (!body) return;
    let extent = 0;
    for (const value of plane.values) if (Number.isFinite(value)) extent = Math.max(extent, Math.abs(value));
    const transform = new Object3D(), color = new Color();
    const neutral = new Color('#384b5a'), red = new Color('#ff695b'), blue = new Color('#4387ff');
    const [width, height, depth] = block.size;
    const cellW = width / plane.cols, cellH = (cutaway ? depth : height) / plane.rows;
    plane.values.forEach((value, index) => {
      const row = Math.floor(index / plane.cols), col = index % plane.cols;
      const strength = extent && Number.isFinite(value) ? Math.abs(value) / extent : 0;
      const lift = 0.014 + strength * Math.min(0.55, height / 3);
      const x = (col + 0.5) * cellW - width / 2;
      if (cutaway) {
        transform.position.set(x, level * height - height / 2 + lift / 2, (row + 0.5) * cellH - depth / 2);
        transform.scale.set(cellW * 0.96, lift, cellH * 0.96);
      } else {
        transform.position.set(x, height / 2 - (row + 0.5) * cellH, depth / 2 + lift / 2);
        transform.scale.set(cellW * 0.96, cellH * 0.96, lift);
      }
      transform.updateMatrix();
      body.setMatrixAt(index, transform.matrix);
      if (Number.isFinite(value)) color.copy(neutral).lerp(value < 0 ? blue : red, strength);
      else color.set(Number.isNaN(value) ? '#ffff00' : value > 0 ? '#ff00ff' : '#52147a');
      body.setColorAt(index, color);
    });
    body.instanceMatrix.needsUpdate = true;
    if (body.instanceColor) body.instanceColor.needsUpdate = true;
    body.computeBoundingSphere();
  }, [plane, block, cutaway, level]);
  return <instancedMesh ref={mesh} position={block.position} args={[undefined, undefined, plane.values.length]}
    onPointerMove={event => { event.stopPropagation(); onCell(event.instanceId ?? null); }}
    onPointerOut={() => onCell(null)}
    onClick={event => { if (event.delta < 5) { event.stopPropagation(); onClick(); } }}>
    <boxGeometry/><meshBasicMaterial toneMapped={false}/>
  </instancedMesh>;
}

function City({ layout, block, cutaway, onSelect, onHover, children }: {
  layout: Layout; block?: CityBlock; cutaway: boolean; onSelect: Select; children: ReactNode;
  onHover: (block: CityBlock | null) => void;
}) {
  const depth = layout.bounds.depth;
  return <>
    <ambientLight intensity={0.7}/><directionalLight intensity={1.65} position={[8, 15, 12]}/>
    <hemisphereLight args={['#ffffff', '#c7bfd1', 1.05]}/>
    {layout.decks.map(deck => <group key={deck.z}>
      <mesh position={[0, -0.16, deck.z]}><boxGeometry args={[deck.width, 0.28, deck.depth]}/>
        <meshStandardMaterial color={deck.layer === null ? '#ddd9ea' : '#e9e6f3'} roughness={0.75}/><Edges color="#a49abd"/>
      </mesh>
    </group>)}
    <mesh position={[0, 0.04, depth / 2]}>
      <boxGeometry args={[0.27, 0.08, depth]}/><meshBasicMaterial color="#7664cf" toneMapped={false}/>
    </mesh>
    <mesh position={[0, 0.045, depth / 2]}>
      <boxGeometry args={[0.65, 0.02, depth]}/><meshBasicMaterial color="#b0a2ec" transparent opacity={0.18} depthWrite={false}/>
    </mesh>
    <Buildings blocks={layout.blocks} selected={block} cutaway={cutaway} onSelect={onSelect} onHover={onHover}/>
    {block && <mesh position={block.position} scale={block.size}>
      <boxGeometry/><meshBasicMaterial visible={false}/><Edges color="#40377b" scale={1.015}/>
    </mesh>}
    {children}
  </>;
}

function SelectedTensor({ tensor, block, onSelect, children }: {
  tensor?: TensorRef; block?: CityBlock; onSelect: () => void;
  children: (surface: ReactNode, cutaway: boolean) => ReactNode;
}) {
  const [selection, setSelection] = useState({id: tensor?.tensor_id, head: 0});
  const head = selection.id === tensor?.tensor_id ? selection.head : 0;
  const [plane, setPlane] = useState<Plane | null>(null);
  const [error, setError] = useState('');
  const [attempt, retry] = useState(0);
  const [cell, setCell] = useState<number | null>(null);
  const fixed = useMemo(() => (tensor?.shape.slice(0, -2) ?? []).map((_, i) => i === 0 ? head : 0), [tensor, head]);
  useEffect(() => {
    setPlane(null); setCell(null); setError('');
    if (!tensor?.shape.length || tensor.shape.some(dimension => dimension < 1)) return;
    const controller = new AbortController();
    const vector = tensor.shape.length === 1;
    const rows = vector ? 1 : tensor.shape.at(-2)!;
    const cols = tensor.shape.at(-1)!;
    const step = Math.max(1, Math.ceil(Math.max(rows, cols) / 48));
    fetchPlane(tensor.tensor_id, tensor.shape, fixed, step, controller.signal).then(values => {
      if (controller.signal.aborted) return;
      const sampledRows = Math.ceil(rows / step), sampledCols = Math.ceil(cols / step);
      if (values.length !== sampledRows * sampledCols) throw new Error('切片长度与张量形状不一致');
      setPlane({ values, rows: sampledRows, cols: sampledCols, step, fixed, vector });
    }).catch(reason => {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : '张量切片读取失败');
    });
    return () => controller.abort();
  }, [tensor, fixed, attempt]);
  const current = plane?.fixed === fixed ? plane : null;
  const cutaway = !!(block?.kind === 'attention' && tensor?.shape.length === 3);
  const value = cell !== null && current && cell < current.values.length ? current.values[cell] : null;
  const coord = current && cell !== null ? [...fixed,
    ...(current.vector ? [] : [Math.floor(cell / current.cols) * current.step]), (cell % current.cols) * current.step] : [];
  const surface = block && current && tensor && <Surface block={block} plane={current} cutaway={cutaway}
    level={(head + 0.5) / tensor.shape[0]} onCell={setCell} onClick={onSelect}/>;
  return <>
    {children(surface, cutaway)}
    <div className={styles.footer}>
      {tensor && <div><span className={styles.legendDot}/> {tensor.role === 'parameter' ? '权重矩阵' : '选中张量'} <code>{tensor.name}</code> <code>[{tensor.shape.join(', ')}]</code></div>}
      {fixed.length > 0 && tensor && <label>{tensor.axis_names[0] === 'head' ? '注意力头' : '首轴索引'}
        <input type="number" min={0} max={tensor.shape[0] - 1} value={head} onChange={e => {
          const n = e.currentTarget.valueAsNumber; if (Number.isInteger(n) && n >= 0 && n < tensor.shape[0]) setSelection({id: tensor.tensor_id, head: n});
        }}/>{fixed.length > 1 && <small>其他前置轴固定为 0</small>}</label>}
      {error ? <div role="alert">{error} <button onClick={() => retry(i => i + 1)}>重试读取</button></div> :
        current ? <div className={styles.scale}><span>负值</span><i/><span>正值</span>
          <span>取样步长 {current.step} · {current.rows} × {current.cols} 格</span>
          {value !== null && <output>[{coord.join(', ')}] = {exactScalar(value)}</output>}</div> :
          <small role="status">{tensor?.shape.length ? '正在读取张量切片…' : '此模块没有可显示的张量切片。'}</small>}
    </div>
  </>;
}

export function TensorCity3D({ trace, selectedOpId, selectedTensorId, onSelect }: Props) {
  const layout = useMemo(() => buildCityLayout(trace), [trace]);
  const [preset, setPreset] = useState<Preset>('overview');
  const [rotating, setRotating] = useState(false);
  const [revision, setRevision] = useState(0);
  const [canvasKey, setCanvasKey] = useState(0);
  const [supported, setSupported] = useState(hasWebGL2);
  const overlay = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<CityBlock | null>(null);
  const lost = useCallback(() => setSupported(false), []);
  const block = layout.blocks.find(item => selectedOpId && item.opIds.includes(selectedOpId)) ?? layout.blocks[0];
  const op = trace.ops.find(item => item.op_id === selectedOpId) ?? block?.op;
  const tensorId = selectedTensorId ?? (op?.op_id === block?.op.op_id ? block?.tensorId : op?.outputs[0]?.tensor_id);
  const tensor = tensorId ? trace.tensors[tensorId] : undefined;
  const attention = layout.blocks.find(item => item.kind === 'attention' && item.op.layer_idx === op?.layer_idx)
    ?? layout.blocks.find(item => item.kind === 'attention');
  const sweep = useMemo(() => pickSweepOp(trace, selectedOpId), [trace, selectedOpId]);
  const sweeping = preset === 'sweep' && !!sweep;
  const focus = preset === 'attention' ? attention : preset === 'track' ? block : undefined;
  const center: Point3 = sweeping ? [0, 0, 0] : focus?.position ?? layout.bounds.center;
  const radius = sweeping ? 4.8 : focus ? Math.max(2.7, Math.hypot(...focus.size) * 0.77)
    : Math.max(4, Math.hypot(layout.bounds.width, layout.bounds.height, layout.bounds.depth) / 2);
  const choose = (kind: Preset) => {
    setPreset(kind); setRevision(i => i + 1);
    if (kind === 'attention' && attention) onSelect(attention.op.op_id, attention.tensorId ?? undefined);
    if (kind === 'sweep' && sweep && sweep.op_id !== selectedOpId) onSelect(sweep.op_id);
  };
  const retryRenderer = () => { setSupported(hasWebGL2()); setCanvasKey(i => i + 1); };
  const fallback = <div className={styles.unavailable} role="status"><Box size={23}/>
    <p>三维画布不可用，请检查浏览器的 WebGL 2 或硬件加速设置。</p>
    <button onClick={retryRenderer}>重试三维渲染</button>
  </div>;
  const marker = hover ?? block;
  const cityLabels: SceneLabel[] = [];
  if (marker) cityLabels.push({id: 'selected', text: marker.label.split(/\s*[（(]/)[0], active: true,
    position: [marker.position[0], marker.size[1] + 0.85, marker.position[2]]});
  layout.decks.forEach((deck, index) => {
    if (deck.layer === null || deck.layer === block?.op.layer_idx || index % Math.max(1, Math.ceil(layout.decks.length / 8)) === 0) {
      cityLabels.push({id: 'deck-' + index, text: deck.label, position: [-deck.width / 2 - 0.35, 0.15, deck.z]});
    }
  });
  const stage = (content: ReactNode, labels: SceneLabel[]) => <div className={styles.stage} onPointerLeave={() => setHover(null)}>
    {supported ? <CanvasBoundary key={canvasKey} fallback={fallback}>
      <Canvas dpr={[1, 1.6]} camera={{fov: 43, near: 0.05}} fallback={fallback}
        frameloop={rotating ? 'always' : 'demand'}>
        <color attach="background" args={['#f8f7fc']}/>
        <ContextMonitor lost={lost}/>
        <CameraRig center={center} radius={radius} rotating={rotating} revision={revision}/>
        {content}
        <LabelProjector labels={labels} overlay={overlay}/>
      </Canvas>
      <SceneLabelOverlay labels={labels} overlay={overlay}/>
    </CanvasBoundary> : fallback}
  </div>;
  return <section className={styles.panel} aria-label="三维张量空间">
    <div className={styles.toolbar}>
      <div className={styles.heading}><h3>{sweeping ? '矩阵乘法扫掠' : '三维张量城'}</h3>
        <small>{sweeping ? sweep?.display_name : `${layout.blocks.length} 个计算模块`}</small></div>
      <div className={styles.presets} role="group" aria-label="三维视角">
        {([{ key: 'overview', label: '全景俯瞰', icon: Box }, { key: 'track', label: '跟踪当前算子', icon: Crosshair },
          { key: 'attention', label: '聚焦注意力立方体', icon: Focus }, { key: 'sweep', label: '3D MatMul 特写', icon: ScanLine }] as const)
          .map(({key, label, icon: Icon}) => <button key={key} aria-pressed={preset === key}
            disabled={key === 'attention' ? !attention : key === 'sweep' ? !sweep : !block}
            onClick={() => choose(key)}><Icon size={13}/>{label}</button>)}
        <button aria-pressed={rotating} onClick={() => setRotating(!rotating)}><Orbit size={13}/>自动缓慢环绕</button>
      </div>
      <div className={styles.controls}><label>模块 <select aria-label="三维计算模块" value={block?.op.op_id ?? ''} onChange={e => {
        const picked = layout.blocks.find(item => item.op.op_id === e.target.value);
        if (picked) { onSelect(picked.op.op_id, picked.tensorId ?? undefined); if (!sweeping) setPreset('track'); }
      }}>{layout.blocks.map(item => <option key={item.op.op_id} value={item.op.op_id}>
        {item.op.layer_idx === null ? '' : `第 ${item.op.layer_idx + 1} 层 · `}{item.label}</option>)}</select></label>
        <label><input type="checkbox" checked={sweeping} disabled={!sweep}
          onChange={e => choose(e.target.checked ? 'sweep' : 'overview')}/>播放 3D MatMul 扫掠演示</label>
      </div>
    </div>
    {sweeping && sweep ? <MatMulSweep key={trace.trace_id + sweep.op_id} trace={trace} op={sweep} renderScene={stage}/> :
      <SelectedTensor tensor={tensor} block={block} onSelect={() => { if (op) onSelect(op.op_id, tensorId ?? undefined); }}>
        {(surface, cutaway) => stage(<City layout={layout} block={block} cutaway={cutaway}
          onSelect={onSelect} onHover={setHover}>{surface}</City>, cityLabels)}
      </SelectedTensor>}
    {!sweeping && <div className={styles.highway}><i/>残差流 (Residual Highway)</div>}
  </section>;
}

export default TensorCity3D;
