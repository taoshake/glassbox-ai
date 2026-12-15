import { useEffect, useState } from 'react';
import { fetchPlane } from '../../api/client';
import type { TensorRef } from '../../types/api';
import { exactScalar } from '../common/ScalarFormat';
import { VirtualTensorGrid } from '../inspector/VirtualTensorGrid';
import { MatrixHeatmapGL } from '../webgl/MatrixHeatmapGL';
import styles from './Backprop.module.css';

export function planeCoordinate(rank: number, fixed: number[], row: number, col: number) {
  return rank === 1 ? [col] : [...fixed, row, col];
}

function scalarText(stats: TensorRef['stats']) {
  if (stats?.numel !== 1) return '缺少标量统计';
  if (stats.min !== null) return exactScalar(stats.min);
  if (stats.neg_inf_count) return '−∞';
  if (stats.pos_inf_count) return '+∞';
  if (stats.nan_count) return 'NaN';
  return '缺少标量值';
}

interface Selection {
  selectedCoord?: number[] | null;
  onSelect?: (coord: number[]) => void;
}

function Plane({ tensor, fixed, grid, selectedCoord, onSelect }: Selection & {
  tensor: TensorRef; fixed: number[]; grid: boolean;
}) {
  const [data, setData] = useState<Float32Array>();
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [localCoord, setLocalCoord] = useState<number[] | null>(null);
  useEffect(() => {
    const request = new AbortController();
    fetchPlane(tensor.tensor_id, tensor.shape, fixed, 1, request.signal).then(values => {
      if (!request.signal.aborted) setData(values);
    }).catch(reason => {
      if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : '无法读取张量平面。');
    });
    return () => request.abort();
  }, [tensor, fixed, attempt]);
  if (error) return <div role="alert">{error} <button onClick={() => {
    setError(''); setAttempt(current => current + 1);
  }}>重试</button></div>;
  if (!data) return <p role="status">正在读取张量平面…</p>;
  const cols = tensor.shape.at(-1)!;
  const rows = tensor.shape.at(-2) ?? 1;
  const coord = selectedCoord === undefined ? localCoord : selectedCoord;
  const selected: [number, number] | null = coord && fixed.every((index, axis) => index === coord[axis])
    ? [coord.at(-2) ?? 0, coord.at(-1)!] : null;
  const props = {
    rows, cols, data, selected,
    originalCoord: (row:number,col:number)=>planeCoordinate(tensor.shape.length, fixed, row, col),
    onCellClick(row: number, col: number) {
      const point = planeCoordinate(tensor.shape.length, fixed, row, col);
      setLocalCoord(point);
      onSelect?.(point);
    },
  };
  return <>
    {grid ? <VirtualTensorGrid {...props} /> : <MatrixHeatmapGL {...props} />}
    {coord && selected && <p className={styles.readout}>坐标 <code>[{coord.join(', ')}]</code>
      <span>数值 <strong>{exactScalar(data[selected[0] * cols + selected[1]])}</strong></span></p>}
  </>;
}

function PlaneControls({ tensor, grid, setGrid, ...selection }: Selection & {
  tensor: TensorRef; grid: boolean; setGrid: (showGrid: boolean) => void;
}) {
  const [fixed, setFixed] = useState(() => tensor.shape.slice(0, -2).map(() => 0));
  return <>
    <div className={styles.controls}>
      {fixed.map((value, axis) => tensor.shape[axis]>1 && <label key={axis}>切片轴 {tensor.axis_names[axis]} <input
        type="number" min={0} max={tensor.shape[axis] - 1} value={value}
        onChange={event => {
          const next = event.currentTarget.valueAsNumber;
          if (Number.isInteger(next) && next >= 0 && next < tensor.shape[axis]) {
            setFixed(current => current.map((index, i) => axis === i ? next : index));
          }
        }} /></label>)}
      <div role="group" aria-label="张量显示方式" className={styles.controls}>
        <button aria-pressed={!grid} onClick={() => setGrid(false)}>热力图</button>
        <button aria-pressed={grid} onClick={() => setGrid(true)}>数值表</button>
      </div>
    </div>
    <Plane key={fixed.join(',')} tensor={tensor} fixed={fixed} grid={grid} {...selection} />
  </>;
}

export function TensorPlaneViewer({ tensor, title, ...selection }: Selection & { tensor?: TensorRef; title: string }) {
  const [grid, setGrid] = useState(false);
  return <section className={styles.plane} aria-label={title}>
    <h3>{title}</h3>
    {tensor ? <>
      <p className={styles.meta}>{tensor.shape.length
        ? <><code>[{tensor.shape.join(' × ')}]</code> · {tensor.axis_names.join(' × ')} · </>
        : '标量 · '}float32</p>
      {tensor.shape.length ? <PlaneControls key={tensor.tensor_id} tensor={tensor} grid={grid} setGrid={setGrid} {...selection} />
        : <output className="reading">{scalarText(tensor.stats)}</output>}
    </> : <p role="status">此次追踪缺少该张量的元数据。</p>}
  </section>;
}
