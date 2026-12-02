export type StructureKind = 'embedding' | 'layer' | 'finalNorm' | 'vocabulary' | 'sampling' | 'inputNorm'
  | 'query' | 'key' | 'value' | 'head' | 'attentionOutput' | 'residual' | 'postNorm'
  | 'gate' | 'up' | 'mix' | 'down' | 'router' | 'expert' | 'combine' | 'other'
  | 'loss' | 'optimizer' | 'target' | 'gradient' | 'moment' | 'weight';

export interface StructurePart {
  id: string;
  kind: StructureKind;
  label: string;
  description: string;
  layer: number | null;
  opIds: string[];
  /** An operation actually executed here, when available. */
  opId?: string;
  tensorId?: string;
  headIndex?: number;
  kvHeadIndex?: number;
  expertIndex?: number;
}

export interface StructureEdge {
  from: string;
  to: string;
  kind: 'flow' | 'residual' | 'route' | 'gradient' | 'update';
}

export interface StructureStage extends StructurePart {
  parts: StructurePart[];
  edges: StructureEdge[];
}

export interface ModelStructure {
  trainingPhase?: 'forward' | 'loss' | 'backward' | 'update';
  /** False for an architecture built from the loaded model before a forward run. */
  hasTrace?: boolean;
  stages: StructureStage[];
  edges: StructureEdge[];
  heads: number;
  kvHeads: number;
  /** Canonical module for step navigation; head-specific picks can share operations. */
  opLocation: Map<string, {stageId: string; partId?: string}>;
}
