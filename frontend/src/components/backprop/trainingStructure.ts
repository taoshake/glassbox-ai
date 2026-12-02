import type { BackwardOpRecord, BackwardTraceSummary } from '../../types/extended';
import type { ModelStructure, StructureEdge, StructureKind, StructurePart, StructureStage } from '../macro/structureTypes';
import { buildTrainingGraph } from './trainingGraph';
import type { LossView, OptimizerView } from './trainingGraph';

export type TrainPhase = NonNullable<ModelStructure['trainingPhase']>;
export const trainPhases: {id: TrainPhase; title: string; description: string}[] = [
  {id:'forward', title:'前向预测', description:'词元从左向右经过模型，词表投影给出下一词元的分数。'},
  {id:'loss', title:'预测损失', description:'把词表分数与文本中实际的下一个词元对照，将每个位置的误差汇总为损失。'},
  {id:'backward', title:'梯度回传', description:'从右侧损失出发，沿紫色箭头将梯度传回词表投影、各层和嵌入权重。'},
  {id:'update', title:'权重更新', description:'AdamW 使用裁剪后的梯度更新两个动量，再把新权重写回对应参数。'},
];

const lossStage = 'training:loss', optimizerStage = 'training:optimizer';
export const phaseStage = {forward:'stage:embedding',loss:lossStage,backward:lossStage,update:optimizerStage};
const unitKinds: Record<string,StructureKind> = {
  scores:'vocabulary', targets:'target', nll:'loss', total:'loss', aux:'router', seed:'loss', logitsGrad:'gradient',
  gradient:'gradient', first:'moment', second:'moment', old:'weight', apply:'optimizer',
};

function unitStage(id: string, label: string, description: string, kind: StructureKind,
  nodes: {id:string;label:string;explanation:string}[], edges: {source:string;target:string}[]): StructureStage {
  return {id, label, description, kind, layer:null, opIds:[],
    parts:nodes.map(n => ({id:id+'/'+n.id, label:n.label, description:n.explanation, kind:unitKinds[n.id], layer:null, opIds:[]})),
    edges:edges.map(e => ({from:id+'/'+e.source,to:id+'/'+e.target,kind:kind === 'loss' ? 'flow' : 'update'}))};
}

/** The training tape has module-level gradients: schematics never substitute an
 * inference head, expert routing trace, or weight from another run. */
export function trainingOwner(part: StructurePart, result?: BackwardTraceSummary): BackwardOpRecord | undefined {
  const block = ({
    embedding:'embed_tokens', vocabulary:'lm_head', finalNorm:'final_norm', inputNorm:'input_ln', postNorm:'post_ln',
    query:'self_attn', key:'self_attn', value:'self_attn', head:'self_attn', attentionOutput:'self_attn',
    router:'mlp', expert:'mlp', combine:'mlp', gate:'mlp', up:'mlp', mix:'mlp', down:'mlp', loss:'loss',
  } as Partial<Record<StructureKind,string>>)[part.kind];
  return block ? result?.backward_ops.find(op => op.layer_idx === part.layer && op.block === block) : undefined;
}

export function weightsForPart(part: StructurePart, result: BackwardTraceSummary) {
  if (part.kind === 'layer') return [...new Set(result.backward_ops.filter(o => o.layer_idx === part.layer)
    .flatMap(o => o.param_grads.map(p => p.param_name)))];
  const owner = trainingOwner(part,result);
  const weights = owner?.param_grads ?? [];
  const suffix: Partial<Record<StructureKind,string[]>> = {
    query:['.q_proj.','.q_norm.'], key:['.k_proj.','.k_norm.'], value:['.v_proj.'], attentionOutput:['.o_proj.'],
    gate:['.gate_proj.'], up:['.up_proj.'], down:['.down_proj.'], router:['.gate.'],
  };
  const filter = part.kind === 'expert' ? ['.experts.'+part.expertIndex+'.'] : suffix[part.kind];
  if (part.kind === 'combine' || part.kind === 'mix') return [];
  return weights.filter(w => !filter || filter.some(segment => w.param_name.includes(segment))).map(w => w.param_name);
}

/** A tied embedding/LM projection can own the same optimizer state. */
export function parameterStages(result: BackwardTraceSummary, name: string) {
  const ids = new Set<string>();
  for (const op of result.backward_ops) {
    if (!op.param_grads.some(p => p.param_name === name)) continue;
    if (op.layer_idx !== null) ids.add('layer:'+op.layer_idx);
    else if (op.block === 'embed_tokens') ids.add('stage:embedding');
    else if (op.block === 'lm_head') ids.add('stage:lm_head');
    else if (op.block === 'final_norm') ids.add('stage:final_norm');
  }
  return [...ids];
}

export function buildTrainingMachine(base: ModelStructure, phase: TrainPhase, result?: BackwardTraceSummary, parameter?: string): ModelStructure {
  const course = buildTrainingGraph(result);
  const lossNode = course.children!.find(n => n.id === 'loss')!;
  const optNode = course.children!.find(n => n.id === 'update')!;
  const loss = unitStage(lossStage, '训练损失', lossNode.explanation, 'loss', phase === 'backward' ? [
    {id:'seed',label:'交叉熵起点',explanation:'总损失中交叉熵这一项的导数为 1，由此开始回传。'},
    {id:'logitsGrad',label:'词表分数梯度',explanation:'交叉熵比较预测与正确目标，把各词表分数的梯度传回语言模型头。'},
  ] : lossNode.children!, phase === 'backward' ? [{source:'seed',target:'logitsGrad'}] : lossNode.edges!);
  if (phase === 'backward') loss.edges = loss.edges.map(e => ({...e, kind:'gradient'}));
  const optimizer = unitStage(optimizerStage, 'AdamW 优化器', optNode.explanation, 'optimizer', optNode.children!, optNode.edges!);
  // Training consumes logits at every prediction position; there is no sampling stage.
  const body = base.stages.filter(stage => stage.kind !== 'sampling').map(stage => {
    let edges = stage.edges;
    if (phase === 'backward') edges = edges.filter(e => e.kind !== 'route').map(e => ({
      from:e.to, to:e.from, kind:e.kind === 'residual' ? 'residual' as const : 'gradient' as const,
    }));
    if (phase === 'update' || phase === 'loss') edges = [];
    return {...stage,edges};
  });
  const backbone: StructureEdge[] = body.slice(1).map((s,i) => ({from:body[i].id,to:s.id,kind:'flow'}));
  const last = body.at(-1);
  const scored: StructureEdge[] = last ? [{from:last.id,to:loss.id,kind:'flow'}] : [];
  if (result && result.aux_loss !== 0) {
    for (const s of body.filter(s => s.parts.some(p => p.kind === 'router'))) {
      scored.push({from:s.id,to:loss.id,kind:'route'});
    }
  }
  let edges: StructureEdge[] = backbone;
  if (phase === 'loss') edges = scored;
  if (phase === 'backward') edges = [...backbone,...scored].map(e => ({from:e.to,to:e.from,kind:'gradient'}));
  if (phase === 'update') {
    const owners = result ? (parameter ? parameterStages(result,parameter) : []) : ['stage:embedding'];
    edges = owners.map(to => ({from:optimizer.id,to,kind:'update'}));
  }
  return {...base, hasTrace:false, trainingPhase:phase, stages:[...body,loss,optimizer], edges};
}

export type TrainingReading =
  | {kind:'module'; op:BackwardOpRecord; side?:'input'|'output'}
  | {kind:'metric'; field:LossView}
  | {kind:'parameter'; field:OptimizerView};

export function readingFor(part: StructurePart | undefined, phase: TrainPhase, result?: BackwardTraceSummary): TrainingReading | undefined {
  if (!part || !result) return;
  if (part.id.startsWith(optimizerStage) || phase === 'update') {
    if (!result.adamw_params.length) return;
    if (!part.id.startsWith(optimizerStage) && !weightsForPart(part,result).length) return;
    const suffix = part.id.split('/')[1];
    const field = part.id.startsWith(optimizerStage) && ['old','gradient','first','second'].includes(suffix)
      ? suffix as OptimizerView : 'apply';
    return {kind:'parameter',field};
  }
  if (part.id.startsWith(lossStage)) {
    const field = part.id.split('/')[1];
    const op = result.backward_ops.find(item => item.block === 'loss');
    if (phase === 'backward') return op && {kind:'module', op, side:field === 'logitsGrad' ? 'input' : 'output'};
    if (field === 'scores') return op && {kind:'module', op, side:'input'};
    return {kind:'metric',field:['targets','nll','aux'].includes(field) ? field as LossView : 'total'};
  }
  const op = trainingOwner(part,result);
  return op && {kind:'module',op};
}
