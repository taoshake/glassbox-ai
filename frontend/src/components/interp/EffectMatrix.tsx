import { normalizeEffectMatrix, type EffectRows } from './causal';
import { formatNumber, styles } from './shared';

interface EffectMatrixProps {
  rows: EffectRows;
  label: string;
  tokenColumns?: string[];
}

export function EffectMatrix({ rows, label, tokenColumns }: EffectMatrixProps) {
  const matrix = normalizeEffectMatrix(rows, tokenColumns?.length);
  const peak = matrix.reduce((outer, row) =>
    row.reduce<number>((inner, value) => Math.max(inner, Math.abs(value ?? 0)), outer), 0);
  if (!matrix.length || !matrix[0].length) return <p className={styles.empty}>此结果没有矩阵数据。</p>;

  return <div className={styles.scroll} tabIndex={0} role="region" aria-label={label}>
    <table className={styles.table} aria-label={label}>
      <thead><tr>
        <th scope="col">层 × {tokenColumns ? '词元' : '头'}</th>
        {matrix[0].map((_, col) => <th key={col} scope="col">
          {tokenColumns ? tokenColumns[col] ?? `位置 ${col}` : `H${col}`}
        </th>)}
      </tr></thead>
      <tbody>{matrix.map((row, layer) => <tr key={layer}>
        <th scope="row">L{layer}</th>
        {row.map((value, col) => {
          if (value === null) return <td key={col} aria-label="缺少数据">—</td>;
          const strength = peak === 0 ? 0 : Math.abs(value) / peak;
          const rgb = value < 0 ? '185, 102, 66' : '33, 139, 115';
          return <td key={col} title={String(value)}
            style={{ backgroundColor: `rgba(${rgb}, ${0.75 * strength})`, fontVariantNumeric: 'tabular-nums' }}>
            {value > 0 ? '+' : ''}{formatNumber(value, 4)}
          </td>;
        })}
      </tr>)}</tbody>
    </table>
  </div>;
}
