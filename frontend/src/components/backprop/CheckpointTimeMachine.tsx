import { useEffect, useMemo, useState } from 'react';
import { fetchPlane } from '../../api/client';
import { extendedApi } from '../../api/extended';
import type { TensorRef } from '../../types/api';
import type { TrainingSnapshot } from '../../types/extended';
import { MatrixHeatmapGL } from '../webgl/MatrixHeatmapGL';
import { normalizeSnapshotSteps, snapshotIndex } from './snapshotIndex';
import styles from './Checkpoint.module.css';

interface CheckpointProps {
  sessionId: string;
  steps: number[];
}

interface PlaneResult {
  tensor: TensorRef;
  head: number | null;
  data?: Float32Array;
  error?: string;
}

function useSnapshotPlane(tensor: TensorRef | undefined, head: number | null) {
  const [result, setResult] = useState<PlaneResult | null>(null);
  useEffect(() => {
    if (!tensor) return;
    const controller = new AbortController();
    fetchPlane(tensor.tensor_id, tensor.shape, head === null ? [] : [head], 1, controller.signal)
      .then(data => {
        if (!controller.signal.aborted) setResult({ tensor, head, data });
      })
      .catch(error => {
        if (!controller.signal.aborted) setResult({ tensor, head, error: String(error) });
      });
    return () => controller.abort();
  }, [tensor, head]);
  return { result, current: result !== null && result.tensor === tensor && result.head === head };
}

function SnapshotMatrix({ result, current }: ReturnType<typeof useSnapshotPlane>) {
  const shape = result?.tensor.shape;
  return <div className={styles.matrix}>
    {current && result?.data && shape && <MatrixHeatmapGL
      key={result.tensor.tensor_id+'/'+result.head} data={result.data}
      rows={shape[shape.length - 2]} cols={shape[shape.length - 1]} probabilityScale={result.head!==null}
      originalCoord={result.head===null ? undefined : (row,col)=>[result.head!,row,col]} />}
    {!current && <p className={styles.waiting} role="status">正在读取矩阵…</p>}
    {current && result?.error && <p role="alert">矩阵读取失败。{result.error}</p>}
  </div>;
}

function Timeline({ sessionId, steps }: CheckpointProps) {
  const saved = useMemo(() => normalizeSnapshotSteps(steps), [steps]);
  const [selected, setSelected] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [preferredWeight, setPreferredWeight] = useState('');
  const [preferredHead, setPreferredHead] = useState(0);
  const [retry, setRetry] = useState(0);
  const index = snapshotIndex(saved, selected);
  const step = saved[index];
  const nextStep = saved[index + 1];
  const [snapshot, setSnapshot] = useState<TrainingSnapshot | null>(null);
  const [issue, setIssue] = useState<{ step: number; message: string } | null>(null);

  useEffect(() => {
    if (step === undefined) return;
    let current = true;
    setIssue(null);
    extendedApi.getTrainingSnapshot(sessionId, step)
      .then(result => {
        if (result.step !== step) throw new Error('服务器返回的快照步数与请求不符。');
        if (current) setSnapshot(result);
      })
      .catch(error => {
        if (current) setIssue({ step, message: error instanceof Error ? error.message : '无法读取快照。' });
      });
    return () => { current = false; };
  }, [sessionId, step, retry]);

  const currentStep = snapshot !== null && snapshot.step === step;
  const weights = Object.values(snapshot?.tensors ?? {}).filter(ref => ref.role === 'parameter' && ref.shape.length === 2);
  const weight = weights.find(ref => ref.name === preferredWeight)
    ?? weights.find(ref => ref.name.endsWith('.q_proj.weight')) ?? weights[0];
  const attention = snapshot?.tensors.attention;
  const heads = attention?.shape.length === 3 ? attention.shape[0] : 0;
  const head = Math.max(0, Math.min(preferredHead, heads - 1));
  const weightPlane = useSnapshotPlane(currentStep ? weight : undefined, null);
  const attentionPlane = useSnapshotPlane(currentStep && heads ? attention : undefined, head);
  const loaded = weightPlane.current && attentionPlane.current && Boolean(weightPlane.result?.data && attentionPlane.result?.data);
  const error = issue && issue.step === step ? issue.message : null;
  const failed = Boolean(error || (currentStep && (!heads || !weight))
    || (weightPlane.current && weightPlane.result?.error) || (attentionPlane.current && attentionPlane.result?.error));

  useEffect(() => {
    if (!playing) return;
    if (failed || (loaded && nextStep === undefined)) {
      setPlaying(false);
      return;
    }
    if (!loaded) return;
    const timer = window.setTimeout(() => setSelected(nextStep), 1100);
    return () => window.clearTimeout(timer);
  }, [playing, failed, loaded, step, nextStep]);

  function togglePlayback() {
    if (!playing) setSelected(nextStep === undefined ? saved[0] : step);
    setPlaying(!playing);
  }

  return <section className={`panel ${styles.checkpoint}`}>
    <div className={styles.heading}>
      <h3>训练快照对比 <small>Checkpoints</small></h3>
      {saved.length > 0 && <span>{saved.length} 个快照</span>}
    </div>
    {step === undefined ? <p className={styles.note}>到达快照间隔或完成最后一步后，此处会显示保存的权重与注意力。</p> : <>
      <div className={styles.timeline}>
        <strong>第 {step} 步</strong>
        <input type="range" aria-label="选择训练快照" aria-valuetext={`第 ${step} 步`} min={0} max={saved.length - 1}
          value={index} disabled={saved.length < 2} onChange={event => {
            setPlaying(false);
            setSelected(saved[Number(event.target.value)]);
          }} />
        <button type="button" disabled={saved.length < 2} onClick={togglePlayback} aria-pressed={playing}>
          {playing ? '暂停播放' : '自动播放演化'}
        </button>
        <button type="button" aria-pressed={selected === null} onClick={() => { setPlaying(false); setSelected(null); }}>
          跟随最新快照
        </button>
      </div>
      {error && <p role="alert">快照读取失败。{error}</p>}
      {!currentStep && !error && <p className={styles.waiting} role="status">正在读取第 {step} 步快照…</p>}
      {currentStep && !error && <><p className={styles.note}>快照保存这一步更新后的权重，以及当批第一段训练文本的注意力。每步抽到的文本可能不同，注意力图的变化也受输入影响。</p>
      <div className={styles.matrices}>
        <section>
          <h4>核心权重 <small>Weight · 第 {snapshot.layer_idx + 1} 层</small></h4>
          {weight ? <>
            <label className={styles.selector}>投影矩阵
              <select aria-label="快照投影矩阵" value={weight.name} onChange={event => {setPlaying(false);setPreferredWeight(event.target.value);}}>
                {weights.map(ref => <option key={ref.tensor_id} value={ref.name}>
                  {ref.name.replace(`model.layers.${snapshot.layer_idx}.`, '')} · {ref.shape.join(' × ')}
                </option>)}
              </select>
            </label>
            <SnapshotMatrix {...weightPlane} />
          </> : <p role="alert">此快照缺少二维权重。</p>}
        </section>
        <section>
          <h4>注意力概率 <small>Attention · 第 {snapshot.layer_idx + 1} 层</small></h4>
          {heads > 0 && attention ? <>
            <label className={styles.selector}>注意力头
              <select aria-label="快照注意力头" value={head} onChange={event => {setPlaying(false);setPreferredHead(Number(event.target.value));}}>
                  {Array.from({ length: heads }, (_, i) => <option value={i} key={i}>第 {i+1} 个头</option>)}
              </select>
              <small>查询 × 键 · {attention.shape.slice(-2).join(' × ')}</small>
            </label>
            <SnapshotMatrix {...attentionPlane} />
          </> : <p role="alert">此快照缺少多头注意力矩阵。</p>}
        </section>
      </div></>}
      {failed && <button type="button" onClick={() => setRetry(value => value + 1)}>重新读取快照</button>}
    </>}
  </section>;
}

export function CheckpointTimeMachine(props: CheckpointProps) {
  return <Timeline key={props.sessionId} {...props} />;
}
