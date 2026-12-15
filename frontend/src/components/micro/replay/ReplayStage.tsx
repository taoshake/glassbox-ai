import { useEffect, useMemo, useRef, useState } from 'react';
import { api } from '../../../api/client';
import type { OpRecord, TraceSummary } from '../../../types/api';
import { axisLabel, type VectorCursor } from '../vectorSlice';
import { scalarText } from '../provenanceFormat';
import { ReplayCanvas } from './ReplayCanvas';
import { ReplayExplanation } from './ReplayExplanation';
import { loadReplayFrame, replayCoord, replayAxisText, replayPeers } from './replayData';
import { buildReplayScene } from './replayScenes';
import type { ReplayContext, ReplayFrame, ReplayPlane } from './replayTypes';
import styles from './ReplayStage.module.css';

interface Props {
  trace: TraceSummary;
  op: OpRecord;
  slot: number;
  cursor: VectorCursor;
  onSlot: (slot: number) => void;
  onCoord: (coord: number[]) => void;
  onLayer: (layer: number) => void;
  onPause: () => void;
  onFallback: () => void;
  onReady: (opId: string | null) => void;
}

export default function ReplayStage({trace, op, slot, cursor, onSlot, onCoord, onLayer, onPause, onFallback, onReady}: Props) {
  const binding = op.outputs[slot], ref = trace.tensors[binding.tensor_id];
  const context = useMemo<ReplayContext>(() => ({trace, op, slot, cursor, coord: replayCoord(ref, op, binding.slot, cursor)}),
    [trace, op, slot, cursor, ref, binding.slot]);
  const {coord} = context;
  const key = JSON.stringify([trace.trace_id, op.op_id, binding.slot, coord, cursor]);
  const [loaded, setLoaded] = useState<{key: string; frame?: ReplayFrame; error?: string}>();
  const [attempt, setAttempt] = useState(0);
  const [canvasAvailable, setCanvasAvailable] = useState(false);
  const [picked, setPicked] = useState<{key: string; title: string; coord: number[]; value?: string; error?: string}>();
  const pickVersion = useRef(0);
  const [pickRetry, setPickRetry] = useState<(() => void) | null>(null);
  const current = loaded?.key === key ? loaded : undefined;
  const frame = current?.frame ?? null;
  const operand = picked?.key === key ? picked : undefined;
  const layers = useMemo(() => [...new Set(replayPeers(trace.ops, op).map(step => step.layer_idx!))], [trace, op]);
  useEffect(() => {
    const controller = new AbortController();
    onReady(null);
    loadReplayFrame(context, controller.signal, buildReplayScene).then(frame => {
      if (controller.signal.aborted) return;
      setLoaded({key,frame});
      onReady(op.op_id);
    }).catch(reason => {
      if (controller.signal.aborted) return;
      setLoaded({key,error: reason instanceof Error ? reason.message : '读取本步数据失败。'});
      onPause();
    });
    return () => { controller.abort(); pickVersion.current++; };
  }, [context, key, attempt, onReady, onPause, op.op_id]);

  function pick(plane: ReplayPlane, raw: number[]) {
    onPause();
    pickVersion.current++;
    setPicked(undefined);
    setPickRetry(null);
    if (plane.role === 'output') { onCoord(raw); return; }
    const read = () => {
      const ticket = ++pickVersion.current;
      const item = {key, title: plane.title, coord: raw};
      setPicked(item);
      api.value(plane.ref.tensor_id, raw).then(value => {
        if (ticket === pickVersion.current) setPicked({...item, value: scalarText(value)});
      }).catch(reason => {
        if (ticket === pickVersion.current) {
          setPicked({...item, error: reason instanceof Error ? reason.message : '单格读取失败。'});
          setPickRetry(() => read);
        }
      });
    };
    read();
  }
  function changeAxis(i: number, n: number) {
    if (!Number.isInteger(n) || n < 0 || n >= ref.shape[i]) return;
    const next = [...coord]; next[i] = n;
    onCoord(next);
  }

  const instances = frame?.planes.reduce((sum, p) => sum + p.values.length, 0) ?? 0;
  const actual = frame && scalarText(frame.actual);
  const windows = frame?.planes.filter(p => (p.ref.shape.at(-2) ?? 1) > p.rows.length || (p.ref.shape.at(-1) ?? 1) > p.cols.length);
  return <section aria-label="逐步 3D 回放" className={styles.stage}
    data-trace-id={trace.trace_id} data-op-id={op.op_id} data-op-index={op.op_index}
    data-output-slot={binding.slot} data-coordinate={coord.join(',')} data-value={actual ?? undefined}
    data-status={frame ? 'ready' : current?.error ? 'error' : 'loading'} data-visible-instances={canvasAvailable ? instances : 0}>
    <div className={styles.header} title={`记录步号 ${op.op_index} · ${op.op_type} · ${op.op_id}`}>
      <h3>{op.display_name}</h3><p>{frame?.plan.explanation ?? op.zh_explain}</p>
    </div>
    <div className={styles.controls}>
      {op.layer_idx !== null && layers.length > 1 && <label>模型层 <select aria-label="3D 回放模型层" value={op.layer_idx} onChange={e => onLayer(+e.target.value)}>
        {layers.map(layer => <option key={layer} value={layer}>第 {layer + 1} 层</option>)}</select></label>}
      {op.outputs.length > 1 && <label>查看输出 <select aria-label="3D 输出槽" value={slot} onChange={e => onSlot(+e.target.value)}>
        {op.outputs.map((out, i) => <option key={out.slot} value={i}>{({cos:'位置余弦', sin:'位置正弦', indices:'专家编号', weights:'入选权重'} as Record<string,string>)[out.slot] ?? out.slot}（{out.slot}）</option>)}</select></label>}
      {ref.axis_names.map((axis,i) => <label key={axis + i}>{axisLabel(axis)}
        {ref.shape[i] <= 64 ? <select value={coord[i]} aria-label={'3D 坐标：' + axis}
          onChange={e => changeAxis(i, +e.target.value)}>
          {Array.from({length:ref.shape[i]}, (_, n) => <option key={n} value={n}>
            {axis === 'head' || axis === 'kv_head' || axis === 'selected_expert' ? `第 ${n+1} 个` : replayAxisText(context, ref, axis, n)}</option>)}
        </select> : <input type="number" aria-label={'3D 坐标：' + axis} min={0} max={ref.shape[i]-1}
          key={op.op_id + '/' + coord[i]} defaultValue={coord[i]} onBlur={e => {
            const n = e.currentTarget.valueAsNumber;
            if (Number.isInteger(n) && n >= 0 && n < ref.shape[i]) changeAxis(i, n);
            else e.currentTarget.value = String(coord[i]);
          }} onKeyDown={e => {if(e.key === 'Enter') e.currentTarget.blur();}}/>}
      </label>)}
      {ref.axis_names.at(-1) === 'vocab' && <button onClick={() => {
        const next = [...coord]; next[next.length - 1] = trace.next_token.sampled_token_id;
        if (ref.axis_names[0] === 'token') next[0] = trace.tokens.length - 1;
        onCoord(next);
      }}>定位本次选中的词元</button>}
    </div>
    {current?.error && <p role="alert">{current.error} <button onClick={() => {setLoaded(undefined); setAttempt(n => n+1);}}>重新读取本步</button> <button onClick={onFallback}>回到二维</button></p>}
    {!frame && !current?.error && <p role="status" className={styles.status}>正在读取本次运算的张量…</p>}
    <div className={styles.comparison}>
      <div className={styles.visual}>
        <ReplayCanvas traceId={trace.trace_id} frame={frame} onPick={pick} onFallback={onFallback} onAvailableChange={setCanvasAvailable}/>
        {frame && <details className={styles.windows}><summary>
          {windows?.length ? '局部窗口（原始索引） · ' + windows.map(p => p.title + '：' +
            (p.ref.shape.length > 1 ? `行 ${p.rows[0]}–${p.rows.at(-1)}/${p.ref.shape.at(-2)}，` : '') +
            `列 ${p.cols[0]}–${p.cols.at(-1)}/${p.ref.shape.at(-1)}`).join(' · ') : '查看张量轴、槽位与绘制范围'}
        </summary><ul>{frame.planes.map(p => <li key={p.key}><strong>{p.title}</strong> <code>{p.slot}</code> ·
          {p.ref.axis_names.map(axisLabel).join(' × ') || '标量'} [{p.ref.shape.join(', ')}] ·
          {p.coord.length > 2 && <> 固定前置坐标 [{p.coord.slice(0,-2).join(', ')}] · </>}
          {p.ref.shape.length > 1 && <> 行 {p.rows[0]}–{p.rows.at(-1)} · </>}
          列 {p.cols[0]}–{p.cols.at(-1)}，步长 1
        </li>)}</ul></details>}
        {operand && <p className={styles.operand}>{operand.title} · 原始坐标 [{operand.coord.join(', ')}]　
          {operand.error ? <span role="alert">{operand.error} <button onClick={() => pickRetry?.()}>重试</button></span> : operand.value ?? '正在读取…'}</p>}
      </div>
      <div className={styles.explainer}>
        {frame && <ReplayExplanation key={key} context={context} frame={frame}/>}
      </div>
    </div>
  </section>;
}
