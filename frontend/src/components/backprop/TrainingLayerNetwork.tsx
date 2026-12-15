import { useId, useRef, useState, type KeyboardEvent } from 'react';
import { ArrowUpRight, ChevronLeft, ChevronRight } from 'lucide-react';
import type { BackwardOpRecord, BackwardTraceSummary } from '../../types/extended';
import { GraphBreadcrumbs, type LessonCrumb } from '../common/LessonGraph';
import { VectorMatrixMap } from '../common/VectorMatrixMap';
import type { TrainingNode } from './trainingGraph';
import { ModuleRule } from './TrainingFormula';
import styles from './TrainingLayerNetwork.module.css';

type Direction = 'forward' | 'backward';
const windowSize = 5;
const forwardPairs = ['input_ln/self_attn', 'self_attn/post_ln', 'post_ln/mlp'];
const shortNames: Record<string, string> = {
  input_ln: '注意力前归一化', self_attn: '自注意力', post_ln: '前馈前归一化', mlp: '前馈网络',
};

/** A line encodes a permitted dependency, never a measured attention weight. */
export function trainingLinks(ops: BackwardOpRecord[], positions: number[], direction: Direction) {
  const links: { column: number; from: number; to: number }[] = [];
  for (let column = 0; column < ops.length - 1; column++) {
    const first = ops[column].block, next = ops[column + 1].block;
    const pair = direction === 'forward' ? first + '/' + next : next + '/' + first;
    if (!forwardPairs.includes(pair)) continue;
    for (const from of positions) for (const to of positions) {
      const connected = pair === 'input_ln/self_attn'
        ? (direction === 'forward' ? from <= to : from >= to)
        : from === to;
      if (connected) links.push({ column, from, to });
    }
  }
  return links;
}

export function TrainingLayerNetwork({ group, direction, result, tokenIndex, setTokenIndex, openModule, crumbs, initialModule }: {
  group: TrainingNode; direction: Direction; result: BackwardTraceSummary;
  tokenIndex: number; setTokenIndex: (i: number) => void; openModule: (id: string) => void;
  crumbs: LessonCrumb[]; initialModule?: string;
}) {
  const ops = (group.children ?? []).flatMap(node => node.readout?.kind === 'module' ? [node.readout.op] : []);
  const [moduleId, setModuleId] = useState(initialModule);
  const [expanded, setExpanded] = useState(false);
  const marker = useId();
  const matrixId = useId();
  const matrixPanel = useRef<HTMLDivElement>(null);
  const activePoint = useRef<HTMLButtonElement>(null);
  const op = ops.find(item => item.op_id === moduleId) ?? ops.find(item => item.block === 'self_attn') ?? ops[0];
  if (!op || !result.tokens.length) return <p role="status">这次记录缺少本层的模块或词元。</p>;
  const backward = direction === 'backward';
  const tensorId = backward ? op.grad_output_tensor_id : op.forward_output_tensor_id;
  const tensor = tensorId ? result.tensors[tensorId] : undefined;
  const hasMatrix = tensor?.shape.at(-2) === result.tokens.length;
  const token = Math.max(0, Math.min(result.tokens.length - 1, tokenIndex));
  const first = Math.floor(token / windowSize) * windowSize;
  const positions = Array.from({length: Math.min(windowSize, result.tokens.length - first)}, (_, i) => first + i);
  const width = ops.length * 100;
  const height = positions.length * 32;
  const y = (pos: number) => (pos - first + .5) * 32;
  const label = (item: BackwardOpRecord) => shortNames[item.block] ?? item.name;
  const select = (item: BackwardOpRecord, pos: number) => {
    setModuleId(item.op_id);
    setTokenIndex(pos);
    setExpanded(false);
  };
  function navigate(event: KeyboardEvent<HTMLButtonElement>, item: BackwardOpRecord, pos: number) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const column = ops.indexOf(item);
    if (event.key === 'ArrowLeft') select(ops[Math.max(0, column - 1)], pos);
    else if (event.key === 'ArrowRight') select(ops[Math.min(ops.length - 1, column + 1)], pos);
    else if (event.key === 'ArrowUp') select(item, Math.max(0, pos - 1));
    else if (event.key === 'ArrowDown') select(item, Math.min(result.tokens.length - 1, pos + 1));
    else return;
    event.preventDefault();
    requestAnimationFrame(() => activePoint.current?.focus({preventScroll: true}));
  }
  function locateRow() {
    setExpanded(false);
    requestAnimationFrame(() => {
      const panel = matrixPanel.current;
      if (!panel) return;
      panel.scrollIntoView({block: 'nearest'});
      panel.querySelector<HTMLButtonElement>('button[data-current="true"]')?.focus({preventScroll: true});
    });
  }
  // The two residual sums sit between recorded modules (and at layer output).
  // Their endpoints are junctions, not additional captured vectors.
  const canonical = ops.map(item => item.block).join('/') ===
    (backward ? 'mlp/post_ln/self_attn/input_ln' : 'input_ln/self_attn/post_ln/mlp');
  const along = (x: number) => backward ? width - x : x;
  const nodesStyle = { gridTemplateColumns: `repeat(${ops.length}, minmax(0,1fr))` };
  return <section className={styles.section} aria-label={group.label + '训练网络'}>
    <GraphBreadcrumbs items={crumbs} />
    <div className={styles.heading}><h2 tabIndex={-1}>{group.label} · {backward ? '梯度回传' : '前向计算'}</h2>
      <span>每个圆点是一条{backward ? '梯度' : '词元'}向量，选中圆点可在矩阵里找到它。</span></div>
    <div className={styles.split}>
      <div className={styles.network}>
        <div className={styles.caption}><strong>{backward ? '损失信号向前面的模块回传' : '词元从左向右经过这一层'}</strong>
          {result.tokens.length > windowSize && <span className={styles.paging}>
            <button type="button" aria-label="网络图上一组词元" disabled={first === 0} onClick={() => select(op, first - windowSize)}><ChevronLeft size={14}/></button>
            {first + 1}–{first + positions.length} / {result.tokens.length}
            <button type="button" aria-label="网络图下一组词元" disabled={first + positions.length >= result.tokens.length}
              onClick={() => select(op, first + windowSize)}><ChevronRight size={14}/></button>
          </span>}</div>
        <div className={styles.chart}>
          <small className={styles.axis}>词元</small>
          <div className={styles.columns} style={nodesStyle}>{ops.map(item => <span key={item.op_id}>{label(item)}</span>)}</div>
          <div className={styles.plot} role="group" aria-label="选择训练模块和词元位置"
            aria-description="方向键切换词元和模块，选中后按 Tab 可定位矩阵中的对应行。" style={nodesStyle}>
            <svg aria-hidden="true" viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" className={styles.links}>
              <defs>{['base','active'].map(type => <marker id={marker + type} key={type} orient="auto" viewBox="0 0 6 6" refX="5" refY="3"
                markerWidth="5" markerHeight="5"><path d="M0 0 6 3 0 6Z" fill={type === 'active' ? '#6652b6' : '#b9b4cb'}/></marker>)}</defs>
              {trainingLinks(ops, positions, direction).map(({column, from, to}) => {
                const lit = (ops[column] === op && from === token) || (ops[column + 1] === op && to === token);
                return <line key={column + '/' + from + '/' + to} x1={column * 100 + 55} y1={y(from)}
                  x2={column * 100 + 139} y2={y(to)} stroke={lit ? '#6652b6' : '#b9b4cb'}
                  strokeWidth={lit ? 1.8 : 1} opacity={lit ? 1 : .67} markerEnd={`url(#${marker}${lit ? 'active' : 'base'})`}/>;
              })}
              {canonical && <g className={styles.skips}>
                {[[7,200],[200,393]].map(([a,b]) => {
                  const start = backward ? along(b) : along(a), end = backward ? along(a) : along(b);
                  return <path key={a} d={`M ${start} ${y(token)} C ${start + 22} ${y(token) - 19}, ${end - 22} ${y(token) - 19}, ${end} ${y(token)}`}/>;
                })}
                {[7,200,393].map(x => <circle key={x} cx={along(x)} cy={y(token)} r="2.1"/>)}
                <line x1="7" x2="38" y1={y(token)} y2={y(token)} />
                <line x1="358" x2="393" y1={y(token)} y2={y(token)} />
              </g>}
            </svg>
            {positions.flatMap(pos => ops.map(item => <button type="button" key={item.op_id + '/' + pos}
              data-block={item.block} aria-pressed={item === op && pos === token}
              ref={item === op && pos === token ? activePoint : undefined}
              tabIndex={item === op && pos === token ? 0 : -1}
              aria-label={`${label(item)} · 第 ${pos + 1} 个词元「${result.tokens[pos].display}」${backward ? '的梯度' : '的向量'}`}
              onKeyDown={event => navigate(event, item, pos)} onClick={() => select(item,pos)}><i /></button>))}
          </div>
          <div className={styles.words}>{positions.map(pos => pos === token && hasMatrix
            ? <button key={pos} type="button" className={styles.locator} aria-controls={matrixId}
              aria-label={`看「${result.tokens[pos].display}」的第 ${pos + 1} 行`}
              title={`${label(op)} · 看「${result.tokens[pos].display}」的第 ${pos + 1} 行`} onClick={locateRow}>
              <b>{pos + 1} · {result.tokens[pos].display}</b><small>看第 {pos + 1} 行 ↘</small>
            </button>
            : <span key={pos} title={`第 ${pos + 1} 个词元 · ${result.tokens[pos].display}`}>
              {pos + 1} · {result.tokens[pos].display}
            </span>)}</div>
        </div>
        <p className={styles.legend}>{backward ? '斜线表示哪些后续位置能把梯度传回来。' : '斜线表示注意力能从哪些前文位置取信息。'}
          {canonical && '虚线是所选位置的残差旁路。'}</p>
      </div>
      <div className={styles.readout} id={matrixId} ref={matrixPanel}>
        <ModuleRule op={op} backward={backward} />
        {tensor && hasMatrix ? <VectorMatrixMap key={tensor.tensor_id} tensor={tensor} title={label(op) + (backward ? ' · 输出端梯度' : ' · 输出向量')}
          fixedAxes={tensor.shape.slice(0,-2).map(() => 0)} row={token} rowLabel={r => result.tokens[r]?.display}
          onSelectRow={setTokenIndex} expanded={expanded} onExpandedChange={setExpanded} />
          : <p>这份训练记录没有可按词元位置排列的模块矩阵。</p>}
        <button type="button" className={styles.moduleLink} onClick={() => openModule(op.op_id)}>
          查看{label(op)}的输入、输出与参数 <ArrowUpRight size={13}/></button>
      </div>
    </div>
  </section>;
}
