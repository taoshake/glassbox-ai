import type { OpRecord, TraceSummary } from '../../types/api';
import type { BackwardOpRecord, BackwardTraceSummary } from '../../types/extended';
import type { StructurePart } from '../macro/structureTypes';
import type { TrainPhase } from '../backprop/trainingStructure';

export type MathSource = {
  part?: StructurePart;
  token?: number;
  dimension?: number;
  head?: number;
} & ({
  trace: TraceSummary;
  op?: OpRecord;
  classroom?: 'lookup' | 'attention';
  candidateId?: number;
  selected?: Selection;
  inspect?: (id: string, coord: number[]) => void;
  locate?: (id:string, coord:number[], p:Selection) => void;
} | {
  training: BackwardTraceSummary;
  phase: TrainPhase;
  parameter?: string;
});

export type LessonKind = 'embedding' | 'norm' | 'projection' | 'rotation' | 'match' | 'attention' |
  'values' | 'residual' | 'gate' | 'experts' | 'sampling' | 'shape' | 'loss' | 'gradient' | 'update' | 'module';

export interface Lesson {
  id: string;
  kind: LessonKind;
  name: string;
  group: string;
  layer: number | null;
  /** A lesson may illustrate multiple consecutive operations from the same block. */
  op?: OpRecord;
  module?: BackwardOpRecord;
  /** The saved input, branch and next module input in a training forward pass. */
  residual?: [string, string, string];
  members: string[];
  width?: number;
  heads?: number;
  tokens?: number[];
  rows?: number;
  candidate?: boolean;
}

export interface Selection {
  token: number;
  key: number;
  head: number;
  dim: number;
  row: number;
  term: number;
}
export type Axis = keyof Selection;
export type Ink = 'cyan' | 'pink' | 'gold' | 'mint' | 'lilac' | 'blue' | 'peach' | 'ink' | 'faint';
export type Point = [number,number,number];
export type Scalar = number | string;

export interface VectorTerm {
  name: string;
  symbol: string;
  ink: Ink;
  value: Point;
  factor?: number;
  product?: Point;
  // Recorded cumulative sums let a window start in the middle of a long input.
  start?: Point;
  key?: number;
}
export interface Vectors {
  kind: 'vectors';
  mode: 'add' | 'weight' | 'rotate' | 'normalize' | 'lookup';
  axes: string[];
  terms: VectorTerm[];
  result: VectorTerm;
  intermediate?: VectorTerm;
  angle?: number;
  lookup?: {id: number; text:string; position:number};
  active?: number;
}

export interface Column {
  name: string;
  symbol: string;
  ink: Ink;
  values: Scalar[];
  probability?: boolean;
}
export interface Flow {
  kind:'flow';
  columns: Column[];
  operators: string[];
  labels: string[];
  indices: number[];
  /** Index in the original axis, not within the truncated window. */
  active: number;
  choose?: Axis;
  transform?:string;
  collect?: {label: string; value: Scalar; operator:string; cumulative?: number[]};
}
export interface Chapter {
  title: string;
  insight: string;
  /** Color names in \textcolor are resolved using the current canvas palette. */
  formula: string;
}
export interface Fact {
  label:string;
  value: Scalar;
  ink?: Ink;
  choose?: {axis:Axis;index:number};
  highlight?: boolean;
}
export interface LessonData {
  scene: Vectors | Flow;
  question: string;
  steps: [Chapter, Chapter, Chapter];
  facts: Fact[];
  note: string;
  /** The original output to open in the two-dimensional scalar inspector. */
  target?: {id:string; coord:number[]};
  precision?: {label:string; value:Scalar}[];
  termCount?: number;
}
export const series: Ink[] = ['cyan','pink','mint','lilac','blue','peach'];
