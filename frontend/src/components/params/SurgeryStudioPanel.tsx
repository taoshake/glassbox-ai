import { useEffect, useId, useMemo, useRef, useState } from 'react';
import { api, fetchPlane } from '../../api/client';
import { extendedApi } from '../../api/extended';
import { useAppStore } from '../../store/useAppStore';
import type { ForwardRequest, ModelSummary, ParameterInfo } from '../../types/api';
import type {
  AblationSpec, ActivationEdit, CheckpointDelta, EditMode, SurgeryRequest, SurgeryResult,
  TokenDiffEntry, TopTokenCandidate, WeightEdit,
} from '../../types/extended';
import { formatScalar } from '../common/ScalarFormat';
import { axisLabel } from '../micro/vectorSlice';
import { KatexFormula } from '../common/KatexFormula';
import { MatrixHeatmapGL } from '../webgl/MatrixHeatmapGL';
import { ParamChart } from './ParamChart';
import styles from './SurgeryStudio.module.css';

type Edits = Pick<SurgeryRequest, 'weight_edits' | 'activation_edits' | 'ablations'>;
const modes: Record<EditMode, string> = { set: '设为', add: '加上', scale: '乘以' };
const validIndex = (n: number | null | undefined) => n != null && Number.isSafeInteger(n) && n >= 0;

export function buildSurgeryRequest(forward: ForwardRequest, edits: Edits): SurgeryRequest {
  for (const edit of [...edits.weight_edits, ...edits.activation_edits]) {
    if (!Number.isFinite(edit.value) || Math.abs(edit.value) > 3.4028234663852886e38) {
      throw new Error('编辑值必须是 float32 范围内的有限数。');
    }
    if (edit.coord !== null && (!edit.coord.length || !edit.coord.every(validIndex))) {
      throw new Error('坐标应填写非负整数，用逗号分隔。');
    }
  }
  for (const edit of edits.weight_edits) {
    if (!edit.param_name.trim() || !edit.coord?.length) throw new Error('请选择权重参数并填写单元格坐标。');
  }
  for (const edit of edits.activation_edits) {
    if (!edit.op_type.trim() || (edit.layer_idx !== null && !validIndex(edit.layer_idx))) {
      throw new Error('请选择激活算子和目标层。');
    }
  }
  for (const edit of edits.ablations) {
    const headValid = edit.kind === 'head' ? validIndex(edit.head_idx) : edit.head_idx == null;
    const expertValid = edit.kind === 'expert' ? validIndex(edit.expert_idx) : edit.expert_idx == null;
    if (!validIndex(edit.layer_idx) || !headValid || !expertValid) throw new Error('消融目标的层、头和专家编号必须与消融类型一致。');
  }
  // Each run computes a fresh baseline with the same input, BOS and sampling settings.
  return {
    model_id: forward.model_id, text: forward.text, add_bos: forward.add_bos,
    sampling: forward.sampling && { ...forward.sampling },
    weight_edits: edits.weight_edits.map(edit => ({ ...edit, coord: [...edit.coord] })),
    activation_edits: edits.activation_edits.map(edit => ({ ...edit, op_type: edit.op_type.trim(), coord: edit.coord && [...edit.coord] })),
    ablations: edits.ablations.map(edit => ({ ...edit })),
  };
}

function OperationFields({ edit, onChange }: {
  edit: { mode: EditMode; value: number };
  onChange: (change: Partial<{ mode: EditMode; value: number }>) => void;
}) {
  return <>
    <label>模式<select value={edit.mode} onChange={e => onChange({ mode: e.target.value as EditMode })}>
      {(Object.keys(modes) as EditMode[]).map(mode => <option key={mode} value={mode}>{modes[mode]} ({mode})</option>)}
    </select></label>
    <label>值<input type="number" step="any" value={Number.isFinite(edit.value) ? edit.value : ''}
      onChange={e => onChange({ value: e.currentTarget.valueAsNumber })} /></label>
  </>;
}

function readCoord(text: string): number[] | null {
  const raw = text.trim();
  if (!raw) return null;
  const items = (raw.startsWith('[') && raw.endsWith(']') ? raw.slice(1, -1) : raw).split(/[,，]/);
  return items.map(item => /^\d+$/.test(item.trim()) ? Number(item) : NaN);
}

const layerExamples = new Map([
  ['residual.add_attn', '注意力残差'], ['residual.add_mlp', '前馈残差'],
  ['attn.q_proj', '查询投影'], ['attn.pv_matmul', '注意力值聚合'],
]);
const globalExamples = new Map([['embed_lookup', '词嵌入查表'], ['lm_head.proj', '语言模型头投影']]);

function AblationMatrix({ model, selected, onChange }: {
  model: ModelSummary; selected: AblationSpec[]; onChange: (items: AblationSpec[]) => void;
}) {
  const { num_hidden_layers, num_attention_heads, use_moe, num_experts } = model.config;
  const columns: { title: string; spec: Omit<AblationSpec, 'layer_idx'> }[] = [
    { title: '整层', spec: { kind: 'layer' } }, { title: '注意力', spec: { kind: 'attn' } },
    { title: '前馈', spec: { kind: 'mlp' } },
    ...Array.from({ length: Number(num_attention_heads) }, (_, head_idx) => ({
      title: `头 ${head_idx+1}`, spec: { kind: 'head' as const, head_idx },
    })),
    ...Array.from({ length: use_moe ? Number(num_experts) : 0 }, (_, expert_idx) => ({
      title: `专家 ${expert_idx}`, spec: { kind: 'expert' as const, expert_idx },
    })),
  ];
  const id = (item: AblationSpec) => [item.layer_idx, item.kind, item.head_idx, item.expert_idx].join('/');
  const checked = new Set(selected.map(id));
  return <div className={styles.scroll}><table className={styles.matrix}>
    <caption className={styles.caption}>勾选要在副本中暂时关掉的部件。初次尝试可只关第 1 层的头 1，再比较预测。</caption>
    <thead><tr><th scope="col">层号</th>{columns.map(col => <th key={col.title} scope="col">{col.title}</th>)}</tr></thead>
    <tbody>{Array.from({ length: Number(num_hidden_layers) }, (_, layer_idx) => <tr key={layer_idx}>
      <th scope="row">第 {layer_idx + 1} 层</th>
      {columns.map(({ title, spec }) => {
        const item = { ...spec, layer_idx }, key = id(item);
        return <td key={key}><label className={styles.check}>
          <input type="checkbox" aria-label={`消融第 ${layer_idx + 1} 层 · ${title}`} checked={checked.has(key)}
            onChange={e => onChange(e.target.checked ? [...selected, item] : selected.filter(entry => id(entry) !== key))} />
        </label></td>;
      })}
    </tr>)}</tbody>
  </table></div>;
}

function CandidateChart({ result }: { result: SurgeryResult }) {
  const option = useMemo(() => {
    const tokenId = (item: TopTokenCandidate) => item.token_id ?? item.id;
    const tracks = [result.baseline_top_tokens.slice(0, 10), result.edited_top_tokens.slice(0, 10)];
    const tokens = new Map(tracks.flat().map(item => [tokenId(item), item.display]));
    return {
      legend: { data: ['基准概率', '手术后概率'] }, tooltip: { trigger: 'axis', renderMode: 'richText', confine: true },
      grid: { left: 12, right: 12, top: 54, bottom: 4, containLabel: true },
      xAxis: { type: 'category', data: [...tokens].map(([id, display]) => `${display} #${id}`),
        axisLabel: { rotate: 35, width: 96, overflow: 'truncate' } },
      yAxis: { type: 'value', name: '概率 (%)', min: 0 },
      series: tracks.map((items, i) => {
        const probs = new Map(items.map(item => [tokenId(item), item.prob * 100]));
        return { type: 'bar', name: ['基准概率', '手术后概率'][i], data: [...tokens.keys()].map(id => probs.get(id) ?? null) };
      }),
    };
  }, [result]);
  return <section className="panel"><h3>下一词元候选 <small>Top 10</small></h3>
    <ParamChart label="两轨前十候选词元概率对比" option={option} />
    <small>两次都用采样筛选前的全词表概率。柱子空缺表示这个词元没有进入对应一侧的前十名。下表用干预后减去干预前，单位是百分点。</small>
  </section>;
}

function DiffTable({ title, items }: { title: string; items: TokenDiffEntry[] }) {
  return <section className="panel"><h3>{title}</h3>
    {items.length === 0 ? <p>本次对比没有符合条件的词元。</p> : <div className={styles.scroll}><table className={styles.diffTable}>
      <thead><tr>{['词元', '基准 (%)', '手术后 (%)', '变化 (百分点)'].map(col => <th key={col}>{col}</th>)}</tr></thead>
      <tbody>{items.map(item => <tr key={item.token_id}><th scope="row">{item.display} <small>#{item.token_id}</small></th>
        <td>{formatScalar(item.baseline_prob * 100, 5)}</td><td>{formatScalar(item.edited_prob * 100, 5)}</td>
        <td className={item.prob_delta > 0 ? styles.gain : styles.loss}>{item.prob_delta > 0 ? '+' : ''}{formatScalar(item.prob_delta * 100, 5)}</td>
      </tr>)}</tbody></table></div>}
  </section>;
}

const checkpointNames: Record<string, string> = {
  embed_lookup: '词嵌入', 'residual.add_attn': '注意力残差', 'residual.add_mlp': '前馈残差',
  'rmsnorm.scale': '最终归一化', 'lm_head.proj': '输出投影',
};
function checkpointName(point: CheckpointDelta) {
  return (point.layer_idx === null ? '' : `第 ${point.layer_idx + 1} 层 · `) + (checkpointNames[point.op_type] ?? point.op_type);
}

function DeltaPlane({ tensorId }: { tensorId: string }) {
  const [plane, setPlane] = useState<{ data: Float32Array; rows: number; cols: number; shape: number[]; step: number }>();
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    async function read() {
      const { shape } = await api.meta(tensorId);
      controller.signal.throwIfAborted();
      const rows = shape.at(-2) ?? 1, cols = shape.at(-1)!;
      const step = Math.max(1, Math.ceil(Math.sqrt(rows * cols / 262144)));
      const data = await fetchPlane(tensorId, shape, shape.slice(0, -2).map(() => 0), step, controller.signal);
      if (!controller.signal.aborted) setPlane({ data, rows: Math.ceil(rows / step), cols: Math.ceil(cols / step), shape, step });
    }
    void read().catch(reason => { if (!controller.signal.aborted) setError(String(reason)); });
    return () => controller.abort();
  }, [tensorId]);
  if (error) return <p role="alert">{error}</p>;
  if (!plane) return <p role="status">正在读取差值张量…</p>;
  const labels = (length: number) => Array.from({ length }, (_, i) => String(i * plane.step));
  return <><p title={tensorId}>检查点差值 · 形状 [{plane.shape.join(' × ')}] · 取样步长 {plane.step}</p>
    <MatrixHeatmapGL data={plane.data} rows={plane.rows} cols={plane.cols} rowLabels={labels(plane.rows)} colLabels={labels(plane.cols)}
      originalCoord={(row,col)=>plane.shape.length===1 ? [col*plane.step] :
        [...plane.shape.slice(0,-2).map(()=>0),row*plane.step,col*plane.step]} /></>;
}

function CheckpointChart({ points }: { points: CheckpointDelta[] }) {
  const [index, setIndex] = useState<number | null>(null);
  const option = useMemo(() => ({
    legend: {}, tooltip: { trigger: 'axis', renderMode: 'richText', confine: true },
    grid: { left: 8, right: 8, top: 64, bottom: 4, containLabel: true },
    xAxis: { type: 'category', data: points.map(checkpointName), axisLabel: { rotate: 25 } },
    yAxis: [{ type: 'value', name: 'L2 差异', min: 0 }, { type: 'value', name: '余弦相似度', min: -1, max: 1 }],
    series: [
      { name: 'L2 差异', type: 'line', data: points.map(p => p.l2_diff), symbolSize: 8 },
      { name: '余弦相似度', type: 'line', yAxisIndex: 1, data: points.map(p => p.cosine_similarity), symbolSize: 8 },
    ],
  }), [points]);
  const selected = index !== null ? points[index] : undefined;
  return <section className="panel"><h3>逐层残差流差异 <small>Checkpoint Diff</small></h3>
    <details className={styles.hint}>
      <summary>怎样判断这一步改变了多少？</summary>
      <KatexFormula latex={String.raw`\Delta = y_{\rm edited}-y_{\rm base},\quad d=\sqrt{\sum_i \Delta_i^2}`}/>
      <p>每个格子用干预后的值减去基准值。曲线里的 L2 差异 d 衡量整张量一共变了多少。余弦相似度接近 1 表示方向相似，长度仍可能改变。</p>
    </details>
    <ParamChart label="逐层残差检查点 L2 差异和余弦相似度" option={option} onDataClick={setIndex} />
    <label className={styles.checkpointPicker}>检查点差值热力图<select value={index ?? ''}
      onChange={e => setIndex(e.target.value === '' ? null : Number(e.target.value))}>
      <option value="">点击图中检查点或在此选择</option>
      {points.map((point, i) => <option key={i} value={i}>{checkpointName(point)}</option>)}
    </select></label>
    {selected && (selected.delta_tensor_id ? <DeltaPlane key={selected.delta_tensor_id} tensorId={selected.delta_tensor_id} /> : <p>此检查点没有可用的差值张量。</p>)}
  </section>;
}

interface StudioProps {
  model: ModelSummary;
  parameters: ParameterInfo[];
  weightEdits: WeightEdit[];
  added?: WeightEdit | null;
  onWeightEditsChange: (edits: WeightEdit[]) => void;
}

export function SurgeryStudioPanel({ model, parameters, weightEdits, added, onWeightEditsChange }: StudioProps) {
  const { promptText, addBos, sampling, selectedParamName, activeTrace, openTrace, loadingTrace } = useAppStore();
  const [activations, setActivations] = useState<{ key: number; edit: ActivationEdit }[]>([]);
  const [ablations, setAblations] = useState<AblationSpec[]>([]);
  const [outcome, setOutcome] = useState<{ result: SurgeryResult; request: SurgeryRequest }>();
  const [pending, setPending] = useState(false), [error, setError] = useState('');
  const nextKey = useRef(0), ticket = useRef(0);
  const id = useId();
  const addedCard = useRef<HTMLFieldSetElement>(null);
  useEffect(() => { if (added) addedCard.current?.scrollIntoView?.({ block: 'nearest' }); }, [added]);
  useEffect(() => () => { ticket.current++; }, [model.model_id]);
  const paramsByName = useMemo(() => new Map(parameters.map(p => [p.param_name, p])), [parameters]);
  const defaultParam = paramsByName.get(selectedParamName ?? '') ?? parameters[0];
  const layers = Array.from({ length: Number(model.config.num_hidden_layers) }, (_, i) => i);
  const opNames = useMemo(() => {
    const groups = new Map<number | null, Map<string, string>>();
    if (activeTrace?.model_id === model.model_id) for (const op of activeTrace.ops) {
      const group = groups.get(op.layer_idx) ?? new Map<string, string>();
      group.set(op.op_type, op.display_name);
      groups.set(op.layer_idx, group);
    }
    return groups;
  }, [activeTrace, model.model_id]);
  const changeWeight = (i: number, change: Partial<WeightEdit>) =>
    onWeightEditsChange(weightEdits.map((edit, index) => index === i ? { ...edit, ...change } : edit));
  const changeActivation = (key: number, change: Partial<ActivationEdit>) =>
    setActivations(previous => previous.map(row => row.key === key ? { ...row, edit: { ...row.edit, ...change } } : row));
  let validation = '';
  let request: SurgeryRequest | undefined;
  try {
    for (const edit of weightEdits) {
      const param = paramsByName.get(edit.param_name);
      if (!param || param.shape.length !== edit.coord.length || edit.coord.some((value, i) => value >= param.shape[i])) {
        throw new Error(`权重坐标超出范围，请检查 ${edit.param_name}。`);
      }
    }
    request = buildSurgeryRequest({ model_id: model.model_id, text: promptText, add_bos: addBos, sampling },
      { weight_edits: weightEdits, activation_edits: activations.map(row => row.edit), ablations });
  } catch (reason) { validation = reason instanceof Error ? reason.message : String(reason); }

  const run = async () => {
    if (!request || pending) return;
    const attempt = ++ticket.current;
    setError('');
    setPending(true);
    try {
      const result = await extendedApi.runSurgery(request);
      if (ticket.current === attempt) setOutcome({ request, result });
    } catch (reason) { if (ticket.current === attempt) setError(String(reason)); }
    finally { if (ticket.current === attempt) setPending(false); }
  };
  const openEdited = async (traceId: string) => {
    const attempt = ticket.current;
    await openTrace(traceId);
    const state = useAppStore.getState();
    if (attempt === ticket.current && state.activeTrace?.trace_id === traceId && state.activeWorkbench === 'params') {
      state.jumpToWorkbench('stepper');
    }
  };
  const editCount = weightEdits.length + activations.length + ablations.length;
  const outdated = outcome && JSON.stringify(outcome.request)!==JSON.stringify(request);
  return <div className={styles.studio}>
    <section className="panel">
      <div className={styles.heading}><h3>权重单格手术 <small>Weight Edits · {weightEdits.length}</small></h3>
        <button disabled={!defaultParam} onClick={() => defaultParam && onWeightEditsChange([...weightEdits, {
          param_name: defaultParam.param_name, coord: defaultParam.shape.map(() => 0), mode: 'set', value: 0,
        }])}>添加权重单格</button></div>
      {!weightEdits.length && <p className={styles.hint}>从矩阵点选单元格加入，或在此添加一项权重编辑。</p>}
      {weightEdits.map((edit, i) => {
        const param = paramsByName.get(edit.param_name);
        return <fieldset className={styles.edit} ref={edit === added ? addedCard : undefined} key={i}><legend>权重编辑 {i + 1}</legend>
          {edit === added && <strong className={styles.wide} role="status">✓ 已加入 {edit.param_name} [{edit.coord.join(', ')}]，当前共 {weightEdits.length} 项权重编辑</strong>}
          <label className={styles.wide}>参数<select value={edit.param_name} onChange={e => {
            const selected = paramsByName.get(e.target.value)!;
            changeWeight(i, { param_name: selected.param_name, coord: selected.shape.map(() => 0) });
          }}>{parameters.map(p => <option key={p.param_name}>{p.param_name}</option>)}</select></label>
          {edit.coord.map((v, axis) => <label key={axis}>{axisLabel(param?.axis_names[axis] ?? `轴 ${axis}`)} 坐标<input type="number" min={0}
            max={param ? param.shape[axis] - 1 : undefined} step={1} value={Number.isFinite(v) ? v : ''}
            onChange={e => changeWeight(i, { coord: edit.coord.map((n, a) => a === axis ? e.currentTarget.valueAsNumber : n) })} /></label>)}
          <OperationFields edit={edit} onChange={change => changeWeight(i, change)} />
          <button onClick={() => onWeightEditsChange(weightEdits.filter((_, index) => index !== i))}>移除权重编辑 {i + 1}</button>
        </fieldset>;
      })}
    </section>
    <section className="panel"><div className={styles.heading}><h3>中间激活手术 <small>Activation Edits · {activations.length}</small></h3>
      <button onClick={() => {
        const row = { key: nextKey.current++, edit: { op_type: 'residual.add_attn', layer_idx: 0, coord: null, mode: 'set' as const, value: 0 } };
        setActivations(previous => [...previous, row]);
      }}>添加激活编辑</button></div>
      {activations.map(({ key, edit }, i) => <fieldset className={styles.edit} key={key}><legend>激活编辑 {i + 1}</legend>
        <label>目标层<select value={edit.layer_idx ?? ''} onChange={e => {
          const layer = e.target.value === '' ? null : Number(e.target.value);
          const options = opNames.get(layer);
          const op = options?.has(edit.op_type) ? edit.op_type : options?.keys().next().value ?? (layer === null ? 'embed_lookup' : 'residual.add_attn');
          changeActivation(key, { layer_idx: layer, op_type: op });
        }}><option value="">全局算子</option>{layers.map(layer => <option key={layer} value={layer}>第 {layer + 1} 层</option>)}</select></label>
        <label className={styles.wide}>算子类型<input list={`${id}-ops-${key}`} value={edit.op_type}
          onChange={e => changeActivation(key, { op_type: e.target.value })} />
          <datalist id={`${id}-ops-${key}`}>{[...(opNames.get(edit.layer_idx) ?? (edit.layer_idx === null ? globalExamples : layerExamples))].map(([name, display]) =>
            <option key={name} value={name}>{display}</option>)}</datalist></label>
        <label className={styles.wide}>坐标（留空编辑整张量）<input placeholder="例如 0, 1" onChange={e => changeActivation(key, { coord: readCoord(e.target.value) })} /></label>
        <OperationFields edit={edit} onChange={change => changeActivation(key, change)} />
        <button onClick={() => setActivations(previous => previous.filter(row => row.key !== key))}>移除激活编辑 {i + 1}</button>
      </fieldset>)}
    </section>
    <section className="panel"><h3>结构消融 <small>Ablations · {ablations.length}</small></h3>
      <AblationMatrix model={model} selected={ablations} onChange={setAblations} />
    </section>
    <section className={'panel ' + styles.runner}><div><h3>运行手术对比</h3><p>输入「{promptText}」 · {model.device} · {editCount} 项干预</p></div>
      <button className="primary" disabled={pending || !!validation || (!promptText.length && !addBos)} onClick={run}>
        {pending ? '正在运行两次前向计算…' : model.device.startsWith('cuda') ? '在 GPU 上运行手术对比' : '在 CPU 上运行手术对比'}
      </button>
      {(validation || error) && <div role="alert">{validation || error}</div>}
    </section>
    {outdated && !pending && <p className={styles.hint} role="status">干预清单或输入已改变。重新运行对比后查看新结果。</p>}
    {outcome && !outdated && !pending && <div key={outcome.result.edited_trace_id} className={styles.studio}>
      <div className={styles.heading}><div><h2>双轨对比结果</h2>
        <small>本次运行「{outcome.request.text}」 · 权重 {outcome.request.weight_edits.length} 项 · 激活 {outcome.request.activation_edits.length} 项 · 消融 {outcome.request.ablations.length} 项</small>
      </div><button disabled={loadingTrace || pending} onClick={() => openEdited(outcome.result.edited_trace_id)}>在推理过程中打开手术结果 →</button></div>
      <CandidateChart result={outcome.result} />
      <div className={styles.rankings}><DiffTable title="概率上升最多的词元" items={outcome.result.logit_diff.top_increases} />
        <DiffTable title="概率下降最多的词元" items={outcome.result.logit_diff.top_decreases} /></div>
      <CheckpointChart points={outcome.result.layer_diffs} />
    </div>}
  </div>;
}
