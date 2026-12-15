import { useEffect, useId, useState } from 'react';
import { ArrowRight, ChevronLeft, ChevronRight, GitBranch } from 'lucide-react';
import { fetchTensorSlice } from '../../api/client';
import { useAppStore } from '../../store/useAppStore';
import type { TraceSummary } from '../../types/api';
import { layerGuide } from '../../content/principleGuides';
import { LayerCalculation } from '../common/LayerCalculation';
import { PrincipleCard } from '../common/PrincipleCard';
import { GraphBreadcrumbs, type LessonCrumb } from '../common/LessonGraph';
import { VectorMatrixMap } from '../common/VectorMatrixMap';
import { expertsAt, type LayerPoint, type LayerVectors } from './layerNetwork';
import styles from './InferenceLayerNetwork.module.css';

const windowSize = 6;
const rowHeight = 46;

function AttentionWires({id, head, start, end, selected}: {
  id: string; head: number; start: number; end: number; selected: number;
}) {
  const key = [id, head, start, end].join('/');
  const [result, setResult] = useState<{key: string; data?: Float32Array; error?: string}>();
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    let active = true;
    fetchTensorSlice(id, {fixed_axes: [head], row_start: start, row_end: end, col_start: start, col_end: end})
      .then(slice => {
        if (slice.sliceShape.join() !== [end - start, end - start].join()) throw new Error('注意力切片与当前词元位置不一致。');
        if (active) setResult({key, data: slice.data});
      }).catch(reason => { if (active) setResult({key, error: reason instanceof Error ? reason.message : '注意力连线读取失败。'}); });
    return () => { active = false; };
  }, [key, id, head, start, end, retry]);
  const data = result?.key === key ? result.data : undefined;
  const error = result?.key === key ? result.error : undefined;
  const rows = end - start, y = (i: number) => (i + .5) * rowHeight;
  const emphasis = y(selected - start);
  return <>
    <svg className={styles.wires} viewBox={`0 0 1000 ${rows * rowHeight}`} preserveAspectRatio="none" aria-hidden="true">
      {Array.from({length: rows}, (_, i) => <path key={i} d={`M300 ${y(i)} H900`}
        className={selected === start + i ? styles.activeLine : styles.line} />)}
      {[100, 500].map(x => <path key={x} d={`M${x} ${emphasis} Q${x+200} ${emphasis - 31} ${x+400} ${emphasis}`}
        className={styles.skip} />)}
      {data && Array.from(data, (probability, i) => {
        if (!Number.isFinite(probability) || probability <= 0) return null;
        const query = Math.floor(i / rows), from = y(i % rows), to = y(query);
        return <path key={i} d={`M100 ${from} C180 ${from} 220 ${to} 300 ${to}`}
          className={query + start === selected ? styles.activeLine : styles.line}
          style={{strokeWidth: .65 + 3 * probability}} />;
      })}
    </svg>
    {!data && <div className={styles.loadState} role={error ? 'alert' : 'status'}>
      {error || '正在读取注意力连线…'}{error && <button onClick={() => {setResult(undefined); setRetry(n => n + 1);}}>重试</button>}
    </div>}
  </>;
}

interface LayerNetworkProps {
  network: LayerVectors;
  trace: TraceSummary;
  onInspect: (id:string,coord:number[])=>void;
  token: number;
  head: number;
  point: LayerPoint;
  onSelect: (point: LayerPoint, token: number, head: number) => void;
  onOpenGroup: (id: string) => void;
  onOpenGraph: () => void;
  crumbs: LessonCrumb[];
}

export function InferenceLayerNetwork({ network, trace, token, head, point, onSelect, onOpenGraph, onOpenGroup, onInspect, crumbs }: LayerNetworkProps) {
  const {tokens} = trace;
  const hintId = useId();
  const [expanded, setExpanded] = useState(false);
  const step = network.checkpoints.find(item => item.id === point)!;
  const start = Math.floor(token / windowSize) * windowSize;
  const end = Math.min(tokens.length, start + windowSize);
  const visible = tokens.slice(start, end);
  const title = step.id === 'head' ? `第 ${head + 1} 个注意力头的输出` : step.label;
  const routes = step.id === 'feed' ? expertsAt(network, token) : [];
  useEffect(() => {
    const previous = useAppStore.getState();
    const column = previous.selectedTensorId === step.tensor.tensor_id ? previous.selectedCoord?.at(-1) ?? 0 : 0;
    const selectedCoord = step.id === 'head' ? [head, token, column] : [token, column];
    useAppStore.setState({selectedOpId: step.operation.op_id, selectedTensorId: step.tensor.tensor_id, selectedCoord, selectedParamName: null});
  }, [step, token, head]);
  function select(nextPoint: LayerPoint, nextToken: number, nextHead = head) {
    setExpanded(false);
    onSelect(nextPoint, nextToken, nextHead);
  }
  return <section className={styles.card} aria-label={`第 ${network.layerIndex + 1} 层神经网络`}>
    <GraphBreadcrumbs items={crumbs} />
    <div className={styles.top}>
      <h2>第 {network.layerIndex + 1} 层的神经网络</h2>
      <button type="button" onClick={onOpenGraph}><GitBranch size={14}/>全部算子</button>
    </div>
    <p className={styles.intro} id={hintId}>从左往右，每个圆点代表一个词元在这一步的向量。点圆点定位到矩阵，再点高亮行查看数值。</p>
    <div className={styles.layout}>
      <div className={styles.diagram}>
        <div className={styles.controls}>
          <label>注意力头 <select value={head} onChange={event => select('head', token, Number(event.target.value))}>
            {Array.from({length: network.heads}, (_, i) => <option key={i} value={i}>第 {i + 1} 个</option>)}
          </select></label>
          {tokens.length > windowSize && <div className={styles.pager}>
            <button aria-label="前一组词元" disabled={!start} onClick={() => select(point, Math.max(0, token - windowSize))}><ChevronLeft size={14} /></button>
            <label>词元序号 <input type="number" min={1} max={tokens.length} value={token + 1} onChange={event => {
              const n = event.currentTarget.valueAsNumber; if (Number.isInteger(n) && n >= 1 && n <= tokens.length) select(point, n - 1);
            }} /></label>
            <button aria-label="后一组词元" disabled={end === tokens.length} onClick={() => select(point, Math.min(tokens.length - 1, token + windowSize))}><ChevronRight size={14}/></button>
          </div>}
        </div>
        <div className={styles.plot} role="group" aria-label="选择网络中的词元向量" aria-describedby={hintId}>
          <div className={styles.plotHead}><span>词元</span>
            {network.checkpoints.map(s => <strong key={s.id} data-active={step.id === s.id}>{s.label}</strong>)}
          </div>
          <div className={styles.plotBody}>
            <AttentionWires id={network.attention.tensor_id} head={head} start={start} end={end} selected={token} />
            {visible.map((word, i) => {
              const index = i + start;
              return <div className={styles.row} key={index} style={{height: rowHeight}}>
                <span className={styles.word} data-active={index === token} title={`第 ${index + 1} 个词元 · ${word.display}`}>
                  <small>{index + 1}</small>{word.display}
                </span>
                {network.checkpoints.map(s => <button key={s.id} type="button" data-stage={s.id}
                  aria-label={`${s.label} · 第 ${index + 1} 个词元「${word.display}」`} aria-pressed={s.id === point && index === token}
                  onClick={() => select(s.id, index)} title={`查看「${word.display}」在${s.label}的向量`}><i /></button>)}
              </div>;
            })}
          </div>
        </div>
        <p className={styles.legend}><span className={styles.keyLine} />输入连线越粗，注意力份额越大　<span className={styles.keySkip} />所选词元的残差连接</p>
        {tokens.length > windowSize && <small>仅显示第 {start + 1}–{end} 个词元之间的连线，共 {tokens.length} 个词元。</small>}
        <div className={styles.stepInfo}><p>{step.description}{routes.length > 0 && ` 本次选中了专家编号 ${routes.join('、')}。`}</p>
          <button onClick={() => onOpenGroup(step.groupId)}>查看{step.groupLabel}的运算 <ArrowRight size={14} /></button></div>
      </div>
      <div className={styles.diagram}>
        <VectorMatrixMap tensor={step.tensor} title={title + '矩阵'} fixedAxes={step.id === 'head' ? [head] : []}
          row={token} onSelectRow={index => onSelect(point, index, head)}
          rowLabel={i => tokens[i].display} expanded={expanded} onExpandedChange={setExpanded} />
        <PrincipleCard guide={layerGuide(network.layerIndex,network.expertOps.length>0)}
          example={<LayerCalculation trace={trace} layer={network.layerIndex} token={token}
            onToken={position=>select(point,position)} onOpen={(op,coord)=>onInspect(op.op_id,coord)}/>}/>
      </div>
    </div>
  </section>;
}
