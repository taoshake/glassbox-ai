import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight } from 'lucide-react';
import { fetchTensorSlice } from '../../api/client';
import type { TensorRef } from '../../types/api';
import { exactScalar, formatScalar } from './ScalarFormat';
import styles from './VectorMatrixMap.module.css';

interface Props {
  tensor: TensorRef;
  title: string;
  fixedAxes?: number[];
  row: number;
  onSelectRow: (row: number) => void;
  rowLabel?: (row: number) => string | undefined;
  columnLabel?: (col: number) => string | undefined;
  expanded: boolean;
  onExpandedChange: (open: boolean) => void;
  children?: ReactNode;
  selectedColumn?: number;
  /** A small, already loaded full plane from an immutable observation. */
  planeValues?: Float32Array;
  /** Use the same range for maps displayed as a comparison. */
  colorLimit?: number;
}

/** Read actual samples for large overviews. Exact row requests always use stride 1. */
export function matrixStride(rows: number, cols: number) {
  let step = Math.max(1, Math.ceil(Math.max(rows, cols) / 4096), Math.ceil(Math.sqrt(rows * cols / 131072)));
  while (Math.ceil(rows / step) * Math.ceil(cols / step) > 131072) step++;
  return step;
}

function useSlice(id: string, axes: string, stride: number, start?: number, end?: number, enabled = true) {
  const key = JSON.stringify([id, axes, stride, start, end]);
  const [loaded, setLoaded] = useState<{key: string; values?: Float32Array; error?: string}>();
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    let active = true;
    const fixed = axes ? axes.split(',').map(Number) : [];
    fetchTensorSlice(id, {fixed_axes: fixed, downsample: stride, col_start: start, col_end: end}).then(slice => {
      if (active) setLoaded({key, values: slice.data});
    }).catch(reason => { if (active) setLoaded({key, error: reason instanceof Error ? reason.message : '读取张量失败。'}); });
    return () => { active = false; };
  }, [id, axes, stride, start, end, key, attempt, enabled]);
  return {slice: loaded?.key === key ? loaded : undefined, retry: () => {
    setLoaded(undefined); setAttempt(n => n + 1);
  }};
}

function RowNumbers({ tensor, axes, width, selectedColumn, columnLabel, rowValues }: {
  tensor: TensorRef; axes: string; width: number; selectedColumn?: number; columnLabel?: Props['columnLabel']; rowValues?: Float32Array;
}) {
  const [page, setPage] = useState(() => Math.floor(Math.min(width - 1, Math.max(0, selectedColumn ?? 0)) / 16));
  const [full, setFull] = useState(false);
  const start = page * 16, end = Math.min(width, start + 16);
  const {slice, retry} = useSlice(tensor.tensor_id, axes, 1, start, end, !rowValues);
  const values = rowValues?.subarray(start, end) ?? slice?.values;
  return <div className={styles.numbers}>
    <div className={styles.numberTools}>
      <span>分量 {start}–{end - 1}，共 {width} 个</span>
      <label><input type="checkbox" checked={full} onChange={e => setFull(e.target.checked)} />完整精度</label>
      {width > 16 && <span className={styles.arrows}>
        <button type="button" aria-label="上一组分量" disabled={page === 0} onClick={() => setPage(page - 1)}><ChevronLeft size={14}/></button>
        <button type="button" aria-label="下一组分量" disabled={end === width} onClick={() => setPage(page + 1)}><ChevronRight size={14}/></button>
      </span>}
    </div>
    {slice?.error ? <p role="alert">{slice.error} <button onClick={retry}>重试</button></p> :
      values ? <dl className={styles.values}>{Array.from(values, (v, i) => <div key={i}>
        <dt>{columnLabel?.(start + i) ?? ('分量 ' + (start + i))}</dt>
        <dd title={exactScalar(v)}>{full ? exactScalar(v) : formatScalar(v, 5)}</dd>
      </div>)}</dl> : <p role="status">正在读取这一行…</p>}
  </div>;
}

// White is zero, purple positive and ochre negative. Probabilities share a fixed 0–1 scale.
function paintSamples(canvas: HTMLCanvasElement, data: Float32Array, rows: number, cols: number, scale: number) {
  canvas.width = cols; canvas.height = rows;
  const ctx = canvas.getContext('2d');
  if (!ctx || data.length !== rows * cols) return;
  const pixels = ctx.createImageData(cols, rows);
  const positive = [91, 76, 177], negative = [199, 108, 63], zero = [246, 244, 249];
  const negInf = [82, 20, 122], posInf = [255, 0, 255], nan = [255, 220, 0];
  for (let i = 0; i < data.length; i++) {
    const value = data[i], offset = i * 4;
    const stop = value < 0 ? negative : positive;
    if (Number.isFinite(value)) {
      const t = scale === 0 ? 0 : Math.min(1, Math.abs(value) / scale);
      for (let k = 0; k < 3; k++) pixels.data[offset + k] = zero[k] + t * (stop[k] - zero[k]);
    } else {
      pixels.data.set(Number.isNaN(value) ? nan : value < 0 ? negInf : posInf, offset);
    }
    pixels.data[offset + 3] = 255;
  }
  ctx.putImageData(pixels, 0, 0);
}

/** A narrow band locates even a single row in a tall matrix. If that row
 * falls between overview samples, paint its own values rather than a neighbour's. */
function SelectedStripe({ id, axes, step, width, scale }: {
  id: string; axes: string; step: number; width: number; scale: number;
}) {
  const {slice} = useSlice(id, axes, step);
  const ref = useRef<HTMLCanvasElement>(null);
  useLayoutEffect(() => {
    if (ref.current && slice?.values) paintSamples(ref.current, slice.values, 1, Math.ceil(width / step), scale);
  }, [slice, step, width, scale]);
  return <canvas ref={ref} aria-hidden="true" style={{width: Math.ceil(width / step) * step / width * 100 + '%', height: '100%'}} />;
}

export function VectorMatrixMap(props: Props) {
  const {tensor} = props;
  if (!tensor.shape.length) {
    const stats = tensor.stats;
    const value = stats?.neg_inf_count ? -Infinity : stats?.pos_inf_count ? Infinity : stats?.nan_count ? NaN : stats?.min;
    return <p>{props.title} · 标量 {value == null ? '未记录' : exactScalar(value)}</p>;
  }
  if (tensor.shape.includes(0)) return <p>{props.title} · 本次没有向量经过此处。</p>;
  return <MatrixPlane {...props} />;
}

function MatrixPlane({tensor, title, fixedAxes = [], row, onSelectRow, rowLabel, columnLabel,
  expanded, onExpandedChange, selectedColumn, planeValues, colorLimit, children}: Props) {
  const rows = tensor.shape.at(-2) ?? 1, cols = tensor.shape.at(-1)!;
  const activeRow = Math.max(0, Math.min(rows - 1, row));
  const vector = tensor.shape.length === 1;
  const step = matrixStride(rows, cols), sampleRows = Math.ceil(rows / step), sampleCols = Math.ceil(cols / step);
  const axes = fixedAxes.join(',');
  const {slice, retry} = useSlice(tensor.tensor_id, axes, step, undefined, undefined, !planeValues);
  const canvas = useRef<HTMLCanvasElement>(null);
  const detailsId = useId();
  const probability = tensor.role === 'probs';
  const data = useMemo(() => {
    if (!planeValues) return slice?.values;
    if (step === 1) return planeValues;
    return Float32Array.from({length: sampleRows * sampleCols}, (_, i) =>
      planeValues[Math.floor(i / sampleCols) * step * cols + (i % sampleCols) * step]);
  }, [planeValues, slice, step, sampleRows, sampleCols, cols]);
  const scale = useMemo(() => {
    if (probability) return 1;
    if (colorLimit !== undefined) return colorLimit;
    let magnitude = 0;
    for (const value of data ?? []) if (Number.isFinite(value)) magnitude = Math.max(magnitude, Math.abs(value));
    return magnitude;
  }, [data, colorLimit, probability]);
  useLayoutEffect(() => {
    if (canvas.current && data) paintSamples(canvas.current, data, sampleRows, sampleCols, scale);
  }, [data, sampleRows, sampleCols, scale]);
  const special = useMemo(() => data?.some(value => !Number.isFinite(value)), [data]);
  const name = (i: number) => rowLabel?.(i) || (vector ? '向量' : '第 ' + (i + 1) + ' 行');
  const labelRows = rows <= 6 ? Array.from({length: rows}, (_, i) => i) : [activeRow];
  const labelCols = cols <= 6 ? Array.from({length: cols}, (_, i) => i) : [0, cols - 1];
  const height = Math.max(28, Math.min(144, rows * 25));
  const activate = (i: number) => { onSelectRow(i); onExpandedChange(i !== activeRow || !expanded); };
  const exactAxes = vector ? axes : [...fixedAxes, activeRow].join(',');
  const bandHeight = Math.max(rows > height ? 7 : 3, height / rows);
  return <section className={styles.map} aria-label={title + '的矩阵定位'}>
    <div className={styles.heading}><strong>{title}</strong>
      <small>{vector ? `1 条向量 · ${cols} 个分量` : `${rows} 行 × ${cols} 列`}</small></div>
    {slice?.error ? <p role="alert">{slice.error} <button type="button" onClick={retry}>重试</button></p> :
    <div className={styles.plane} style={{'--map-height': height + 'px'} as CSSProperties}>
      <div className={styles.colAxis} aria-hidden="true">{labelCols.map(i => <span key={i}
        style={cols <= 6 ? {left: (100 * (i + .5) / cols) + '%', maxWidth: (100 / cols) + '%'} : undefined}>
        {columnLabel?.(i) || ('分量 ' + i)}</span>)}</div>
      <div className={styles.rowAxis}>{labelRows.map(i => <button type="button" key={i} data-current={i === activeRow}
        style={{top: Math.min(height - 10, Math.max(10, (i + .5) * height / rows))}}
        title={name(i)} aria-label={'查看' + name(i) + '的数值'} onClick={() => activate(i)}>{name(i)}</button>)}</div>
      <button type="button" className={styles.plot} aria-label={title + '，选择一行查看向量'} aria-expanded={expanded} aria-controls={detailsId}
        onClick={event => {
          const rect = event.currentTarget.getBoundingClientRect();
          const i = event.detail ? Math.floor((event.clientY - rect.top) * rows / rect.height) : activeRow;
          activate(Math.min(rows - 1, Math.max(0, i)));
        }}
        onKeyDown={event => {
          if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
          event.preventDefault(); onSelectRow(Math.max(0, Math.min(rows - 1, activeRow + (event.key === 'ArrowUp' ? -1 : 1))));
        }}>
        {data ? <canvas ref={canvas} aria-hidden="true" style={{width: sampleCols * step / cols * 100 + '%', height: sampleRows * step / rows * 100 + '%'}}/> :
          <span role="status">正在读取矩阵…</span>}
        {data && rows < 20 && cols <= 128 && <i className={styles.grid} aria-hidden="true" style={{backgroundSize: `${100/cols}% ${100/rows}%`}} />}
        <i className={styles.band} aria-hidden="true" style={{top: `clamp(0px, calc(${100*(activeRow+.5)/rows}% - ${bandHeight/2}px), ${height-bandHeight}px)`, height: bandHeight}}>
          {step > 1 && activeRow % step !== 0 && !planeValues &&
            <SelectedStripe key={exactAxes} id={tensor.tensor_id} axes={exactAxes} step={step} width={cols} scale={scale} />}
        </i>
        {selectedColumn !== undefined && selectedColumn >= 0 && selectedColumn < cols &&
          <i className={styles.colMarker} style={{left: (selectedColumn + .5) / cols * 100 + '%'}} />}
      </button>
    </div>}
    <div className={styles.caption}>
      <span>{!vector && <>选中第 {rows > 40 ? <input key={activeRow} type="number" min={1} max={rows} defaultValue={activeRow + 1}
        aria-label="定位矩阵行号" onBlur={ev => {
          const n = ev.currentTarget.valueAsNumber;
          if (Number.isInteger(n) && n >= 1 && n <= rows) onSelectRow(n - 1);
          else ev.currentTarget.value = String(activeRow + 1);
        }} onKeyDown={ev => { if (ev.key === 'Enter') { ev.preventDefault(); ev.currentTarget.blur(); } }} /> : <b>{activeRow + 1}</b>} / {rows} 行{rowLabel?.(activeRow) ? ' · ' + rowLabel(activeRow) : ''}</>}
        {vector && '选中整条向量'}</span>
      <button type="button" className={styles.disclose} aria-controls={detailsId} aria-expanded={expanded}
        onClick={() => onExpandedChange(!expanded)}>{expanded ? '收起数值' : '查看向量数值'} <ChevronDown size={13} /></button>
    </div>
    <div className={styles.legend}>
      {probability ? <><i className={styles.positive}/>颜色越深，概率越大（0–1）</> : <><i className={styles.negative}/>负<i className={styles.zero}/>零<i className={styles.positive}/>正</>}
      {step > 1 && <span>总览每隔 {step} 个坐标取原值，展开可读完整行</span>}
      {special && <span>深紫 −∞ · 洋红 +∞ · 黄 NaN</span>}
    </div>
    <div id={detailsId} hidden={!expanded}>{expanded && (children ?? <RowNumbers key={tensor.tensor_id + '/' + exactAxes}
      tensor={tensor} axes={exactAxes} width={cols} selectedColumn={selectedColumn} columnLabel={columnLabel}
      rowValues={(planeValues ?? (step === 1 ? data : undefined))?.subarray(activeRow * cols, (activeRow + 1) * cols)} />)}</div>
  </section>;
}
