import { useId } from 'react';
import type { RoPEResult } from '../../types/api';
import { KatexFormula } from '../common/KatexFormula';
import { fieldText } from './provenanceFormat';
import styles from './Microscope.module.css';

function RotationClock({ result }: { result: RoPEResult }) {
  const id = useId().replace(/:/g, '');
  const { x_a, x_b, out_a, out_b, angle } = result;
  if (x_a === null || x_b === null || out_a === null || out_b === null || angle === null) {
    return <p>此坐标含非有限值，无法绘制方向。</p>;
  }
  const radius = Math.max(Math.hypot(x_a, x_b), Math.hypot(out_a, out_b));
  const scale = radius > 0 ? 87 / radius : 1;
  const start = Math.atan2(x_b, x_a);
  const turn = angle % (Math.PI * 2);
  const arcPos = (radians: number) => [104 + 29 * Math.cos(radians), 104 - 29 * Math.sin(radians)].join(' ');
  return <svg viewBox="0 0 208 208" role="img" aria-label="同一比例尺上的旋转前后向量和旋转角弧">
    <defs>{[['before', '#94bfff'], ['after', '#7de5c2']].map(([name, color]) =>
      <marker key={name} id={id + name} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">
        <path d="M0 0 L8 4 L0 8 z" fill={color} />
      </marker>)}</defs>
    {[30, 60, 90].map(r => <circle key={r} cx="104" cy="104" r={r} fill="none" stroke="#314554" />)}
    <path d="M7 104 H201 M104 7 V201" stroke="#718392" />
    <g fill="#c0cfda" fontSize="10"><text x="196" y="119">a</text><text x="111" y="12">b</text></g>
    {radius > 0 && turn !== 0 && <path
      d={`M${arcPos(start)} A29 29 0 ${Math.abs(turn) > Math.PI ? 1 : 0} ${turn > 0 ? 0 : 1} ${arcPos(start + turn)}`}
      fill="none" stroke="#e9b974" strokeWidth="2" />}
    <line x1="104" y1="104" x2={104 + x_a * scale} y2={104 - x_b * scale} stroke="#94bfff"
      strokeWidth="3.5" markerEnd={`url(#${id}before)`} />
    <line x1="104" y1="104" x2={104 + out_a * scale} y2={104 - out_b * scale} stroke="#7de5c2"
      strokeWidth="2" strokeDasharray="5 2" markerEnd={`url(#${id}after)`} />
    <circle cx="104" cy="104" r="2.5" fill="white" />
  </svg>;
}

function latexScalar(value: string) {
  return value.replace('−∞', '-\\infty').replace('+∞', '+\\infty').replace('NaN', '\\mathrm{NaN}')
    .replace(/e([+-]?\d+)$/i, '\\times10^{$1}');
}

export function RopeMicroscope({ result }: { result: RoPEResult }) {
  const field = (key: keyof RoPEResult & string) => fieldText(result, key);
  const math = (key: keyof RoPEResult & string) => latexScalar(field(key));
  const latex = `\\begin{bmatrix}${math('out_a')}\\\\${math('out_b')}\\end{bmatrix}\\approx`
    + `\\begin{bmatrix}${math('cos')}&-(${math('sin')})\\\\${math('sin')}&${math('cos')}\\end{bmatrix}`
    + `\\begin{bmatrix}${math('x_a')}\\\\${math('x_b')}\\end{bmatrix}`;
  return <>
    <div className={styles.rope}><RotationClock result={result} />
      <div><h3>旋转角与方向</h3>
        <code>m · θᵢ = {result.token_idx} × {field('theta')} = {field('angle')} 弧度</code>
        <code>cos = {field('cos')} · sin = {field('sin')}</code>
        <code className={styles.before}>实线 · 旋转前 ({field('x_a')}, {field('x_b')})</code>
        <code className={styles.after}>虚线 · 旋转后 ({field('out_a')}, {field('out_b')})</code>
      </div>
    </div>
    <h3>二维旋转矩阵</h3><KatexFormula latex={latex} />
  </>;
}
