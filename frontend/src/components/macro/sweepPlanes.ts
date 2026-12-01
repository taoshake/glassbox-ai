import { fetchPlane, fetchTensorSlice } from '../../api/client';
import type { TensorRef } from '../../types/api';
import type { SweepDescription } from './sweepMath';

export interface SweepPlane {
  rows: number;
  cols: number;
  rowStep: number;
  colStep: number;
  values: Float32Array;
}
export interface SweepPlanes { left: SweepPlane; right: SweepPlane; output: SweepPlane }

// All three faces sample each mathematical axis at the same *original* coordinates.
// Sampling the short and long axes independently preserves short token sequences.
async function readPlane(ref: TensorRef, fixed: number[], rowStep: number, colStep: number, transpose: boolean, signal: AbortSignal): Promise<SweepPlane> {
  const [height, width] = ref.shape.slice(-2);
  const dy = transpose ? colStep : rowStep;
  const dx = transpose ? rowStep : colStep;
  const sampleRows = Math.ceil(height / dy);
  const sampleCols = Math.ceil(width / dx);
  const rows = transpose ? sampleCols : sampleRows;
  const cols = transpose ? sampleRows : sampleCols;
  const values = new Float32Array(rows * cols);
  const copyRow = (row: number, data: Float32Array, offset: number, stride: number) => {
    for (let col = 0; col < sampleCols; col++) {
      values[transpose ? col * cols + row : row * cols + col] = data[offset + col * stride];
    }
  };
  if (dy === dx || height * width <= 65_536) {
    const stride = dy === dx ? dy : 1;
    const data = await fetchPlane(ref.tensor_id, ref.shape, fixed, stride, signal);
    signal.throwIfAborted();
    const sampledWidth = Math.ceil(width / stride);
    for (let row = 0; row < sampleRows; row++) copyRow(row, data, row * (dy / stride) * sampledWidth, dx / stride);
  } else {
    await Promise.all(Array.from({ length: sampleRows }, async (_, row) => {
      const slice = await fetchTensorSlice(ref.tensor_id, { fixed_axes: [...fixed, row * dy], downsample: dx });
      signal.throwIfAborted();
      copyRow(row, slice.data, 0, 1);
    }));
  }
  return { rows, cols, rowStep, colStep, values };
}

export async function readSweep(spec: SweepDescription, head: number, signal: AbortSignal): Promise<SweepPlanes> {
  const fixed = spec.output.shape.length === 3 ? [head] : [];
  const dm = Math.ceil(spec.m / 16), dk = Math.ceil(spec.k / 16), dn = Math.ceil(spec.n / 16);
  const [left, right, output] = await Promise.all([
    readPlane(spec.left, fixed, dm, dk, false, signal),
    readPlane(spec.right, fixed, dk, dn, spec.transposeRight, signal),
    readPlane(spec.output, fixed, dm, dn, false, signal),
  ]);
  return { left, right, output };
}
