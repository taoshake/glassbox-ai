/// <reference types="vite/client" />
import { useEffect, useState, type FormEvent } from 'react';
import { extendedApi } from '../../api/extended';
import { fetchPlane } from '../../api/client';
import type { ParameterInfo } from '../../types/api';
import type {
  EmbeddingNeighborItem, EmbeddingNeighborsResult, ParamSpectrum1D, ParamSpectrum2D,
} from '../../types/extended';
import { formatScalar } from '../common/ScalarFormat';
import { ConceptHelp } from '../common/ConceptHelp';
import { KatexFormula } from '../common/KatexFormula';
import { ParamChart } from './ParamChart';
import styles from './SvdAndNeighbors.module.css';

type Spectrum = ParamSpectrum2D | (ParamSpectrum1D & { values: (number | null)[] });

// A parameter change can remount this view while the same decomposition is still running.
const pending = new Map<string, Promise<Spectrum>>();
function readSpectrum(modelId: string, parameter: ParameterInfo) {
  const key = JSON.stringify([modelId, parameter.param_name, parameter.tensor_id]);
  const previous = pending.get(key);
  if (previous) return previous;
  const task = extendedApi.paramSvd(modelId, parameter.param_name, Math.min(...parameter.shape))
    .then(async (spectrum): Promise<Spectrum> => {
      if (!spectrum.is_1d) return spectrum;
      const values = spectrum.values_preview.length === spectrum.stats.numel
        ? spectrum.values_preview.map(v => typeof v === 'number' ? v : v.value)
        : Array.from(await fetchPlane(parameter.tensor_id, parameter.shape, []), v => Number.isFinite(v) ? v : null);
      return { ...spectrum, values };
    }).finally(() => pending.delete(key));
  pending.set(key, task);
  return task;
}

const plot = {
  tooltip: { trigger: 'axis', confine: true },
  grid: { left: 12, right: 18, top: 42, bottom: 24, containLabel: true },
  legend: { top: 0 },
};

const explanations: Record<string, string> = {
  '奇异值个数': '把矩阵按不同方向分解后得到的数目，等于行数和列数中较小的一个，其中可以包含零。',
  '有效秩': '可以理解为有多少个方向在起主要作用。越小，权重越集中在少数方向上。',
  '谱范数': '选一个长度为 1 的输入向量，矩阵最多能把它的长度放大到这个数。',
  '弗罗贝尼乌斯范数 (Frobenius)': '把全部权重平方后相加，再开平方。对于同样形状的矩阵，越大表示整体权重幅度越大。',
  '条件数': '比较矩阵对最强和最弱方向的放大程度。越大，表示不同方向的响应越不均衡。',
  'L2 范数': '所有元素的平方和开平方，表示整条向量的长度。',
  '元素数': '向量里一共记录了多少个数。',
  '最小值': '本次记录中最小的有限权重。',
  '最大值': '本次记录中最大的有限权重。',
  '均值': '把有限权重相加再除以个数，正负权重可以互相抵消。',
  '标准差': '权重与均值之间的典型偏离程度，越大说明各个权重越分散。',
};

function Metrics({ items }: { items: [string, string][] }) {
  return <dl className={styles.metrics}>
    {items.map(([name, value]) => <div key={name}>
      <dt>{name} <ConceptHelp label={name + '的含义'}>{explanations[name]}</ConceptHelp></dt>
      <dd>{value}</dd>
    </div>)}
  </dl>;
}

function SpectrumView({ modelId, parameter }: { modelId: string; parameter: ParameterInfo }) {
  const [spectrum, setSpectrum] = useState<Spectrum | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    setError('');
    readSpectrum(modelId, parameter).then(result => {
      if (current) setSpectrum(result);
    }).catch((cause: unknown) => {
      if (current) setError(cause instanceof Error ? cause.message : '无法读取权重谱分析。');
    });
    return () => { current = false; };
  }, [modelId, parameter, attempt]);

  return <section className="panel">
    <h3>{parameter.shape.length === 1 ? '一维权重分布' : '奇异值分解'} <small>{parameter.shape.length === 1 ? 'Weight Profile' : 'SVD'}</small></h3>
    {error && <div role="alert">{error} <button onClick={() => setAttempt(count => count + 1)}>重试</button></div>}
    {!spectrum && !error && <p role="status">正在分析权重…</p>}
    {spectrum && (spectrum.is_1d ? <>
      <Metrics items={[
        ['元素数', spectrum.stats.numel.toLocaleString('zh-CN')],
        ['最小值', formatScalar(spectrum.stats.min)], ['最大值', formatScalar(spectrum.stats.max)],
        ['均值', formatScalar(spectrum.stats.mean)], ['标准差', formatScalar(spectrum.stats.std)],
        ['L2 范数', formatScalar(spectrum.stats.l2_norm)],
      ]}/>
      <ParamChart label="按维度查看一维权重值" option={{
        ...plot, xAxis: { type: 'category', data: spectrum.values.map((_, i) => i) },
        yAxis: { type: 'value', scale: true },
        series: [{ name: '权重值', type: 'line', showSymbol: spectrum.values.length === 1, data: spectrum.values }],
      }}/>
      {spectrum.stats.finite_count < spectrum.stats.numel && <small>
        非有限值留空。−∞ {spectrum.stats.neg_inf_count}，+∞ {spectrum.stats.pos_inf_count}，NaN {spectrum.stats.nan_count}。
      </small>}
    </> : <>
      <details className={styles.note}>
        <summary>怎样从矩阵读出主要方向？</summary>
        <KatexFormula latex={String.raw`W=U\,\mathrm{diag}(\sigma_1,\ldots,\sigma_r)\,V^\top,\qquad \sigma_1\ge\cdots\ge\sigma_r\ge0`}/>
        <p>每个奇异值 σ 表示矩阵对一个方向的放大倍数。谱范数取最大的一个，弗罗贝尼乌斯范数取所有奇异值的平方和再开根。这里的条件数用最大值除以最小值，分母最低取 10⁻¹²。</p>
        <KatexFormula latex={String.raw`E_k=\frac{\sum_{i=1}^k\sigma_i^2}{\sum_i\sigma_i^2},\quad p_i=\frac{\sigma_i}{\sum_j\sigma_j},\quad r_{\rm eff}=\exp(-\sum_{p_i>0}p_i\ln p_i)`}/>
        <p>累计能量 E 看前 k 个方向占总平方和的比例。有效秩按奇异值本身的占比计算，越小说明越集中。全零矩阵的累计能量与有效秩都记为 0。</p>
      </details>
      <Metrics items={[
        ['奇异值个数', String(spectrum.rank_total)], ['有效秩', formatScalar(spectrum.effective_rank)],
        ['谱范数', formatScalar(spectrum.spectral_norm)], ['弗罗贝尼乌斯范数 (Frobenius)', formatScalar(spectrum.frobenius_norm)],
        ['条件数', formatScalar(spectrum.condition_number)],
      ]}/>
      <h4>奇异值衰减与累计能量</h4>
      <ParamChart label="奇异值从大到小排列，右轴为累计能量百分比" option={{
        ...plot,
        xAxis: { type: 'category', data: spectrum.singular_values.map((_, i) => i + 1) },
        yAxis: [{ type: 'value' }, { type: 'value', min: 0, max: 100, axisLabel: { formatter: '{value}%' } }],
        series: [
          { name: '奇异值', type: 'line', showSymbol: spectrum.rank_total === 1, data: spectrum.singular_values },
          { name: '累计能量（%）', type: 'line', yAxisIndex: 1, showSymbol: spectrum.rank_total === 1, data: spectrum.cumulative_energy.map(v => v * 100) },
        ],
      }}/>
      <h4>行与列的 L2 范数</h4>
      <p className={styles.note}>按矩阵索引排列，展示前 {spectrum.row_norms.values.length} 行与前 {spectrum.col_norms.values.length} 列。</p>
      <ParamChart label="按行列索引查看 L2 范数" option={{
        ...plot,
        xAxis: { type: 'category', data: Array.from({ length: Math.max(spectrum.row_norms.values.length, spectrum.col_norms.values.length) }, (_, i) => i) },
        yAxis: { type: 'value' },
        series: [
          { name: '行范数', type: 'line', showSymbol: spectrum.row_norms.values.length === 1, data: spectrum.row_norms.values },
          { name: '列范数', type: 'line', showSymbol: spectrum.col_norms.values.length === 1, data: spectrum.col_norms.values },
        ],
      }}/>
    </>)}
  </section>;
}

function NeighborTable({ title, items, sourceId }: { title: string; items: EmbeddingNeighborItem[]; sourceId: number }) {
  return <div className={styles.scroller}>
    <table className={styles.neighbors}>
      <caption>{title} <span>Top {items.length}</span></caption>
      <thead><tr><th scope="col">词元</th><th scope="col">编号</th><th scope="col">余弦相似度</th><th scope="col">L2 距离</th><th scope="col">向量范数</th></tr></thead>
      <tbody>{items.map(item => <tr key={item.token_id}>
        <td><code>{item.display}</code>{item.token_id === sourceId && <small>查询词元</small>}</td>
        <td>{item.token_id}</td>
        <td><div className={styles.similarity}>
          <span className={styles.track} aria-hidden="true"><i style={{
            left: (50 + 50 * Math.min(0, item.cosine_similarity)) + '%',
            width: (50 * Math.abs(item.cosine_similarity)) + '%',
            backgroundColor: item.cosine_similarity < 0 ? '#c26f4e' : '#7160c8',
          }}/></span>
          {formatScalar(item.cosine_similarity)}
        </div></td>
        <td>{formatScalar(item.l2_distance)}</td><td>{formatScalar(item.norm)}</td>
      </tr>)}</tbody>
    </table>
  </div>;
}

type NeighborQuery = { text: string } | { token_id: number };
function Neighbors({ modelId }: { modelId: string }) {
  const [mode, setMode] = useState<'text' | 'id'>('text');
  const [text, setText] = useState('数学');
  const [id, setId] = useState('');
  const [query, setQuery] = useState<NeighborQuery | null>(null);
  const [result, setResult] = useState<EmbeddingNeighborsResult | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    if (!query) return;
    let current = true;
    extendedApi.embeddingNeighbors(modelId, { ...query, top_k: 20 }).then(data => {
      if (current) setResult(data);
    }).catch((cause: unknown) => {
      if (current) setError(cause instanceof Error ? cause.message : '无法检索词嵌入近邻。');
    });
    return () => { current = false; };
  }, [modelId, query]);

  const valid = mode === 'text' ? text.length > 0 : /^\d+$/.test(id.trim()) && Number.isSafeInteger(Number(id));
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!valid) return;
    setError('');
    setResult(null);
    setQuery(mode === 'text' ? { text } : { token_id: Number(id) });
  };
  return <section className="panel">
    <h3>词嵌入近邻 <small>Embedding Neighbors</small></h3>
    <form className={styles.query} onSubmit={submit}>
      <label>查询方式 <select value={mode} onChange={event => setMode(event.target.value === 'id' ? 'id' : 'text')}>
        <option value="text">文本</option><option value="id">词元编号</option>
      </select></label>
      {mode === 'text' ? <label>文本 <input value={text} onChange={event => setText(event.target.value)}/></label>
        : <label>词元编号 <input inputMode="numeric" placeholder="例如 42" value={id} onChange={event => setId(event.target.value)}/></label>}
      <button className="primary" disabled={!valid}>查询近邻</button>
    </form>
    <p className={styles.note}>文本查询只用分词后的第一个词元。近邻按向量方向排序，随机权重下相邻的词元可能语义无关。</p>
    <details className={styles.note}><summary>方向接近和距离小有什么区别？</summary>
      <KatexFormula latex={String.raw`\cos(x,y)=\frac{x^\top y}{\|x\|_2\|y\|_2},\qquad d(x,y)=\sqrt{\sum_i(x_i-y_i)^2}`}/>
      <p>余弦越接近 1，两个词向量的方向越像。任一向量为零时，这里把相似度记作 0。L2 距离还会受向量长度影响。</p>
    </details>
    {error && <p role="alert">{error}</p>}
    {query && !result && !error && <p role="status">正在检索词嵌入…</p>}
    {result && query && <>
      <p className={styles.queryResult}>{'text' in query && <>「{query.text}」 · </>}查询词元 <code>#{result.token_id}</code></p>
      <NeighborTable title="最近词元" items={result.neighbors} sourceId={result.token_id}/>
      <NeighborTable title="最远词元" items={result.farthest} sourceId={result.token_id}/>
    </>}
  </section>;
}

export function SvdAndNeighborsPanel({ modelId, parameter }: { modelId: string; parameter: ParameterInfo }) {
  return <div className={styles.stack}>
    <SpectrumView key={JSON.stringify([modelId, parameter.param_name, parameter.tensor_id])} modelId={modelId} parameter={parameter}/>
    <Neighbors key={modelId} modelId={modelId}/>
  </div>;
}
