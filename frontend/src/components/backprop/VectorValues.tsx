import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { fetchTensorSlice } from '../../api/client';
import type { TensorRef, Token } from '../../types/api';
import { exactScalar, formatScalar } from '../common/ScalarFormat';
import { VectorMatrixMap } from '../common/VectorMatrixMap';
import styles from './Backward.module.css';

export interface VectorColumn { label: string; tensor: TensorRef; signed?: boolean }
const pageSize = 16;

function scalarValue(tensor: TensorRef) {
  const stats = tensor.stats;
  if (stats?.numel !== 1) throw new Error('此标量缺少实测值。');
  if (stats.min !== null) return stats.min;
  if (stats.neg_inf_count) return -Infinity;
  if (stats.pos_inf_count) return Infinity;
  if (stats.nan_count) return NaN;
  throw new Error('此标量缺少实测值。');
}

export async function readVectorColumns(columns: VectorColumn[], fixed: number[], start: number) {
  const shape = columns[0].tensor.shape;
  const length = Math.min(pageSize, (shape.at(-1) ?? 1) - start);
  return Promise.all(columns.map(async ({ tensor }) => {
    if (shape.length !== tensor.shape.length || shape.some((size, axis) => tensor.shape[axis] !== size)) {
      throw new Error('两列张量的形状不同，无法逐坐标比较。');
    }
    if (!shape.length) return Float32Array.of(scalarValue(tensor));
    const slice = await fetchTensorSlice(tensor.tensor_id, {
      fixed_axes: fixed, col_start: start, col_end: start + length,
    });
    if (slice.sliceShape.length !== 1 || slice.offsets[0] !== start || slice.data.length !== length) {
      throw new Error('张量切片的坐标或长度与请求不一致。');
    }
    return slice.data;
  }));
}

function PageValues({ columns, fixed, start, full, targetIndex, tokenLabels, renderDetail }: {
  columns: VectorColumn[]; fixed: number[]; start: number; full: boolean; targetIndex?: number;
  tokenLabels?: Token[]; renderDetail?: (coord: number[]) => ReactNode;
}) {
  const [data, setData] = useState<Float32Array[]>();
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  const drawer = useRef<HTMLDialogElement>(null);
  const [selected, setSelected] = useState<number[] | null>(null);
  useEffect(() => {
    let active = true;
    readVectorColumns(columns, fixed, start).then(values => {
      if (active) setData(values);
    }).catch(reason => {
      if (active) setError(reason instanceof Error ? reason.message : '未能读取张量。');
    });
    return () => { active = false; };
  }, [columns, fixed, start, retry]);
  if (error) return <p role="alert">{error} <button onClick={() => {
    setError(''); setRetry(value => value + 1);
  }}>重试</button></p>;
  if (!data) return <p role="status">正在读取这组坐标的实测数值…</p>;
  const scalar = columns[0].tensor.shape.length === 0;
  return <><div className={styles.vectorScroll}><table className={styles.vectorTable}>
    <thead><tr><th scope="col">坐标</th>{columns.map(column => <th key={column.label} scope="col">{column.label}</th>)}</tr></thead>
    <tbody>{Array.from({ length: data[0].length }, (_, i) => {
      const coord = scalar ? [] : [...fixed, start + i];
      const label = scalar ? '标量' : '[' + coord.join(', ') + ']';
      const token = tokenLabels?.[start + i];
      return <tr key={i} data-target={targetIndex === start + i}><th scope="row">{renderDetail
        ? <button aria-label={'查看坐标 ' + label + ' 的更新公式'} aria-haspopup="dialog" aria-expanded={selected !== null && selected.at(-1) === coord.at(-1)}
          onClick={() => { setSelected(coord); drawer.current?.showModal(); }}>{label}</button>
        : label}{token && ' · ' + token.display}{targetIndex === start + i && ' · 正确词元'}</th>{data.map((values, c) => {
        const value = values[i];
        const signed = columns[c].signed;
        return <td key={c} title={exactScalar(value)} data-sign={signed ? Math.sign(value) : undefined}>
          {signed && value > 0 && Number.isFinite(value) && '+'}{full ? exactScalar(value) : formatScalar(value, 6)}
        </td>;
      })}</tr>;
    })}</tbody>
  </table></div>{renderDetail && <dialog ref={drawer} className={styles.drawer} aria-label="这个权重怎样更新？" onClose={() => setSelected(null)}>
    <header><h3>这个权重怎样更新？</h3><button type="button" aria-label="关闭更新详情" onClick={() => drawer.current?.close()}>×</button></header>
    <div className={styles.drawerBody}>{selected && renderDetail(selected)}</div>
  </dialog>}</>;
}

const axisLabels: Record<string, string> = {
  batch: '批次', token: '词元位置', row: '行号', column: '列', feature: '特征', head: '注意力头',
};

export function VectorValues({ columns, tokens, tokenRows, tokenIndex, setTokenIndex, vocabulary, renderDetail, preferredColumn = 0 }: {
  columns: VectorColumn[]; tokens?: Token[]; tokenRows?: boolean; renderDetail?: (coord: number[]) => ReactNode;
  tokenIndex?: number; setTokenIndex?: (index: number) => void; vocabulary?: boolean; preferredColumn?: number;
}) {
  const tensor = columns[0].tensor;
  const [localAxes, setLocalAxes] = useState(() => tensor.shape.slice(0, -1).map((size, axis) => {
    const id = tokens?.[0]?.id;
    return tokenRows && axis === 0 && id !== undefined && id < size ? id : 0;
  }));
  const tokenAxis = tensor.axis_names.indexOf('token');
  const fixed = useMemo(() => localAxes.map((value, axis) =>
    axis === tokenAxis && tokenIndex !== undefined ? tokenIndex : value), [localAxes, tokenAxis, tokenIndex]);
  const target = vocabulary && tokenIndex !== undefined ? tokens?.[tokenIndex + 1] : undefined;
  const tokenLabels = tensor.axis_names.at(-1) === 'token' ? tokens : undefined;
  const [page, setPage] = useState(() => Math.floor((target?.id ?? (tokenLabels ? tokenIndex ?? 0 : 0)) / pageSize));
  const [full, setFull] = useState(false);
  const [mapIndex, setMapIndex] = useState(preferredColumn);
  const [expanded, setExpanded] = useState(false);
  const width = tensor.shape.at(-1) ?? 1;
  const start = page * pageSize;
  const pages = Math.ceil(width / pageSize);
  const setAxis = (axis: number, next: number) => {
    if (Number.isInteger(next) && next >= 0 && next < tensor.shape[axis]) {
      setExpanded(false);
      if (axis === tokenAxis && setTokenIndex) {
        setTokenIndex(next);
        if (vocabulary) setPage(Math.floor((tokens?.[next + 1]?.id ?? 0) / pageSize));
      }
      else setLocalAxes(current => current.map((value, index) => index === axis ? next : value));
    }
  };
  const pageKey = columns.map(column => column.tensor.tensor_id).join('|') + ';' + fixed.join(',') + ';' + start;
  const mapColumn = columns[mapIndex] ?? columns[0];
  const rowAxis = tensor.shape.length - 2;
  const row = fixed.at(-1) ?? 0;
  const rowLabel = (index: number) => {
    if (tokenRows) {
      const word = tokens?.find(t => t.id === index);
      return `词元编号 ${index}${word ? ` ·「${word.display}」` : ''}`;
    }
    if (rowAxis >= 0 && rowAxis === tokenAxis) return tokens?.[index]?.display;
    return undefined;
  };
  const columnLabel = (index: number) => vocabulary ? '词表编号 ' + index : tokenLabels?.[index]?.display;
  const readout = <>
      <label className={styles.precision}><input type="checkbox" checked={full}
        onChange={event => setFull(event.target.checked)} />完整精度</label>
    <PageValues key={pageKey} columns={columns} fixed={fixed} start={start} full={full}
      targetIndex={target?.id} tokenLabels={tokenLabels} renderDetail={renderDetail} />
    {tensor.shape.length > 0 && <div className={styles.pages}>
      <span>末轴维度 {start}–{Math.min(width - 1, start + pageSize - 1)}，共 {width} 维</span>
      {pages > 1 && <div><button disabled={!page} onClick={() => setPage(page - 1)}>上一页</button>
        <label>第 <input aria-label="维度页码" type="number" min={1} max={pages} value={page + 1}
          onChange={event => { const n = event.target.valueAsNumber; if (Number.isInteger(n) && n >= 1 && n <= pages) setPage(n - 1); }} /> / {pages} 页</label>
        <button disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>下一页</button></div>}
    </div>}
  </>;
  return <div className={styles.vector}>
    <div className={styles.vectorTools}>
      {columns.length > 1 && tensor.shape.length > 0 && <label>矩阵显示 <select value={mapColumn.label} onChange={event => {
        setMapIndex(columns.findIndex(column => column.label === event.target.value)); setExpanded(false);
      }}>{columns.map(column => <option key={column.label}>{column.label}</option>)}</select></label>}
      {fixed.map((value, axis) => tensor.shape[axis] > 1 && <label key={axis}>{tokenRows && axis === 0 ? '词元编号' : axisLabels[tensor.axis_names[axis]] ?? tensor.axis_names[axis]}
        {tensor.axis_names[axis] === 'token' && tokens?.length === tensor.shape[axis]
          ? <select value={value} onChange={event => setAxis(axis, Number(event.target.value))}>
            {tokens.map((token, i) => <option value={i} key={i}>第 {i + 1} 个 · {token.display}</option>)}</select>
          : <input type="number" min={0} max={tensor.shape[axis] - 1} value={value}
            onChange={event => setAxis(axis, event.target.valueAsNumber)} />}
      </label>)}
      {tokenRows && tokens && tokens.length > 0 && <label>句中词元<select value={tokens.some(t => t.id === fixed[0]) ? fixed[0] : ''}
        onChange={event => setAxis(0, Number(event.target.value))}>
        <option value="" disabled>其他词表行</option>
        {tokens.filter((token, i) => tokens.findIndex(t => t.id === token.id) === i)
          .map(token => <option key={token.id} value={token.id}>{token.display} · #{token.id}</option>)}
      </select></label>}
      {target && <button onClick={() => { setPage(Math.floor(target.id / pageSize)); setExpanded(true); }}>定位正确词元「{target.display}」 · 维度 {target.id}</button>}
      {vocabulary && !target && <span>此位置已是句末，本句没有对应的预测目标。</span>}
    </div>
    {tokenRows && <p>当前嵌入向量：{rowLabel(row)}</p>}
    {tensor.shape.length ? <VectorMatrixMap title={mapColumn.label} tensor={mapColumn.tensor}
      fixedAxes={fixed.slice(0, -1)} row={row} onSelectRow={index => { if (rowAxis >= 0) setAxis(rowAxis, index); }}
      rowLabel={rowLabel} columnLabel={columnLabel} selectedColumn={target?.id} expanded={expanded} onExpandedChange={setExpanded}>
      {readout}
    </VectorMatrixMap> : readout}
  </div>;
}
