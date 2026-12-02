import { renderToStaticMarkup } from 'react-dom/server';
import { expect, it } from 'vitest';
import { VectorMatrixMap, matrixStride } from '../components/common/VectorMatrixMap';
import type { TensorRef } from '../types/api';

const tensor: TensorRef = { tensor_id: 'trace:test:out', name: 'layer0.output', role: 'activation',
  shape: [3, 2], axis_names: ['token', 'hidden'], dtype: 'float32', stats: null };
const positions = ['我', '爱', '数学'];
const values = Float32Array.of(1, 2, 3.25, 4.75, 5, 6);
const props = {tensor, planeValues: values, title: '层输出', row: 1, rowLabel: (i: number) => positions[i],
  onSelectRow: () => {}, onExpandedChange: () => {} };

it('先呈现完整矩阵的位置，只有展开才呈现选中行的数值', () => {
  const closed = renderToStaticMarkup(<VectorMatrixMap {...props} expanded={false} />);
  expect(closed).toContain('3 行 × 2 列');
  expect(closed).toContain('查看爱的数值');
  expect(closed).not.toContain('3.25000');
  const opened = renderToStaticMarkup(<VectorMatrixMap {...props} expanded />);
  expect(opened).toContain('3.25000'); expect(opened).toContain('4.75000');
  expect(opened).not.toContain('5.00000');
});

it('小张量逐格取色，大小悬殊的两轴也限制总览读取量和画布尺寸', () => {
  expect(matrixStride(3, 32)).toBe(1);
  for (const [rows, cols] of [[6400,32], [1,150000], [4096,6400], [131072,1]]) {
    const step = matrixStride(rows,cols);
    expect(Math.ceil(rows/step)*Math.ceil(cols/step)).toBeLessThanOrEqual(131072);
    expect(Math.ceil(Math.max(rows,cols)/step)).toBeLessThanOrEqual(4096);
  }
});
