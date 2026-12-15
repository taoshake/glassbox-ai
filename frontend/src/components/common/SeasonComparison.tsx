import { useEffect, useState } from 'react';
import { MatrixHeatmapGL } from '../webgl/MatrixHeatmapGL';
import { VectorMatrixMap } from './VectorMatrixMap';
import { useAppStore } from '../../store/useAppStore';
import { exactScalar, formatScalar } from './ScalarFormat';
import { seasonPrompt, startSeasonExperiment, useSeasonExperiment } from './seasonExperiment';
import styles from './SeasonComparison.module.css';

const percent = (n: number) => (100 * n).toLocaleString('zh-CN', { maximumSignificantDigits: 4 }) + '%';
const views = ['预测概率', '词元向量', '注意力热图'] as const;

export default function SeasonComparison({ close }: { close: () => void }) {
  const {result, busy, message, error} = useSeasonExperiment();
  const [view, setView] = useState<typeof views[number]>('预测概率');
  const [word, setWord] = useState<number>();
  const [head, setHead] = useState(0);
  const [cell, setCell] = useState<[number, number] | null>(null);
  const [exact, setExact] = useState(false);
  const [openVector, setOpenVector] = useState<string>();
  const openLessonTrace = useAppStore(s => s.openLessonTrace);
  const [opening,setOpening] = useState(false);
  const [openError,setOpenError] = useState('');
  useEffect(() => { void startSeasonExperiment(); }, []);
  if (!result) return <div className={styles.body}>
    <p>用独立的小模型学习「四季接龙」，分别在第 0 步和第 100 步用「{seasonPrompt}」预测下一个词元。</p>
    {busy && <p role="status">{message}</p>}
    {error && <p role="alert">{error} <button disabled={busy} onClick={() => void startSeasonExperiment()}>重试实验</button></p>}
  </div>;
  const {before, after, target} = result;
  const labels = before.tokens.map(t => t.display);
  const token = word ?? labels.length - 1;
  const format = (value: number) => exact ? exactScalar(value) : formatScalar(value, 5);
  const samples = [{label: '训练前 · 第 0 步', value: before}, {label: '训练后 · 第 100 步', value: after}];
  return <div className={styles.body}>
    <p>用「{result.corpus}」训练同一个小模型。前后都输入「{seasonPrompt}」，看它给原文中下一个词元「{target.display}」多少概率。</p>
    <div className={styles.views} role="group" aria-label="训练前后观察内容">
      {views.map(v => <button key={v} aria-pressed={view === v} onClick={() => setView(v)}>{v}</button>)}
    </div>
    {view === '预测概率' && <>
      <p>在整个词表里，模型把多少概率分给了正确词元「{target.display}」？这里读取采样筛选之前的概率。</p>
      <div className={styles.pair}>{samples.map(({label, value}) => <section key={label}>
        <h3>{label}</h3><strong className={styles.prob} title={exactScalar(value.targetProbability)}>{percent(value.targetProbability)}</strong>
        <div className={styles.track}><i style={{width: (100 * value.targetProbability) + '%'}} /></div>
        <span>概率最高的词元是「{value.prediction}」</span>
      </section>)}</div>
    </>}
    {view === '词元向量' && <>
      <p>每一行是一个词元经过第 1 层后的向量。两图使用同一色标，点一行可比较训练前后的具体数值。</p>
      <div className={styles.heatPair}>{samples.map(s => <VectorMatrixMap key={s.label} title={s.label}
        tensor={s.value.vectorTensor} planeValues={s.value.vectors}
        colorLimit={Math.max(...before.vectors.map(Math.abs), ...after.vectors.map(Math.abs))}
        row={token} onSelectRow={setWord} rowLabel={i => labels[i]} expanded={openVector === s.label}
        onExpandedChange={open => setOpenVector(open ? s.label : undefined)}>
        <label><input type="checkbox" checked={exact} onChange={e => setExact(e.target.checked)} /> 完整数值</label>
        <div className={styles.scroll} tabIndex={0} aria-label="完整训练前后向量"><table><thead><tr><th>分量</th>{samples.map(item => <th key={item.label}>{item.label}</th>)}</tr></thead>
        <tbody>{Array.from({length: before.width}, (_, i) => <tr key={i}><th scope="row">{i}</th>
          {samples.map(s => { const n = s.value.vectors[token * before.width + i];
            return <td key={s.label} title={exactScalar(n)}>{format(n)}</td>; })}</tr>)}</tbody>
        </table></div>
      </VectorMatrixMap>)}</div>
    </>}
    {view === '注意力热图' && <>
      <p>每一行是正在找线索的词元，每一列是它可以关注的位置。两图都使用 0 到 1 的色标，点击同一格可核对精确权重。</p>
      <label>第 1 层 · 注意力头 <select value={head} onChange={e => setHead(+e.target.value)}>
        {before.attention.map((_, i) => <option key={i} value={i}>{i + 1}</option>)}</select></label>
      <div className={styles.heatPair}>{samples.map(s => <div key={s.label}><h3>{s.label}</h3>
        <MatrixHeatmapGL data={s.value.attention[head]} rows={labels.length} cols={labels.length}
          rowLabels={labels} colLabels={labels} probabilityScale selected={cell} onCellClick={(r,c) => setCell([r,c])} />
      </div>)}</div>
      {cell && <p className={styles.cell}>第 {cell[0]+1} 个词元「{labels[cell[0]]}」分给第 {cell[1]+1} 个词元「{labels[cell[1]]}」的注意力
        {samples.map(s => <span key={s.label}>{s.label} <code>{exactScalar(s.value.attention[head][cell[0] * labels.length + cell[1]])}</code></span>)}</p>}
    </>}
    <button className="primary" disabled={opening} onClick={async()=>{
      setOpening(true);
      setOpenError('');
      try {
        if (await openLessonTrace(after.trace)) close();
      } catch (reason) {
        setOpenError(reason instanceof Error ? reason.message : '打开训练后记录失败，请重试。');
      } finally { setOpening(false); }
    }}>{opening?'正在打开训练后记录…':'在推理页看这次预测 →'}</button>
    {openError && <p role="alert">{openError}</p>}
  </div>;
}
