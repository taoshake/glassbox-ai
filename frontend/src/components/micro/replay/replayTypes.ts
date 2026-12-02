import type { OpRecord, ProvenanceResult, TensorRef, TraceSummary } from '../../../types/api';
import type { VectorCursor } from '../vectorSlice';

export interface ReplayContext {
  trace: TraceSummary;
  op: OpRecord;
  slot: number;
  coord: number[];
  cursor: VectorCursor;
}

export interface ReplayPlaneSpec {
  key: string;
  role: 'input' | 'parameter' | 'output';
  slot: string;
  title: string;
  ref: TensorRef;
  /** Actual tensor coordinate used for the selected operand and window centre. */
  coord: number[];
  rowLimit?: number;
  colLimit?: number;
  /** Absolute value represented by one full-height column. */
  scale?: number;
  mark?: 'row' | 'column' | 'cell';
  /** Additional exact tensor coordinates, e.g. all maxima in the input row. */
  highlights?: number[][];
}

export interface ReplayPlane extends ReplayPlaneSpec {
  rows: number[];
  cols: number[];
  values: Float32Array;
  rowLabels: string[];
  colLabels: string[];
}

export interface ReplayPlan {
  family: string;
  title: string;
  explanation: string;
  planes: ReplayPlaneSpec[];
  /** Keys of operand and result planes connected at their selected cells. */
  connections?: [string, string][];
  facts?: {label: string; value: string}[];
  rotation?: {x: number; y: number; outX: number; outY: number; angle: number};
}

export interface ReplayFrame {
  plan: ReplayPlan;
  planes: ReplayPlane[];
  actual: {value: number | null; special: '-inf' | '+inf' | 'nan' | null};
  provenance?: ProvenanceResult;
}
