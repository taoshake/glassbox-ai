import {
  Activity, Binary, BookOpen, ChartColumn, Combine, Focus,
  GitBranch, GitMerge, Layers3, RotateCcw, Scale, Sigma, SlidersHorizontal,
  SquareStack, Target, TrendingUp, Waypoints,
} from 'lucide-react';
import type { LessonEdge, LessonNode } from '../common/LessonGraph';
import { formatScalar } from '../common/ScalarFormat';
import type { BackwardOpRecord, BackwardTraceSummary } from '../../types/extended';
import { orderedBackwardOps } from './backwardTape';

export type OptimizerView = 'old' | 'gradient' | 'first' | 'second' | 'apply';
export type LossView = 'targets' | 'nll' | 'total' | 'aux';
type ModuleDirection = 'forward' | 'backward';
type TrainingRecord = Pick<BackwardTraceSummary, 'backward_ops' | 'tensors' | 'total_loss' | 'aux_loss'>;
type Readout =
  | { kind: 'module'; op: BackwardOpRecord; direction: ModuleDirection; side?: 'input' | 'output' }
  | { kind: 'loss'; field: LossView }
  | { kind: 'optimizer'; field: OptimizerView };

export interface TrainingNode extends LessonNode {
  explanation: string;
  children?: TrainingNode[];
  edges?: LessonEdge[];
  readout?: Readout;
}

const sequence = (nodes: TrainingNode[]): LessonEdge[] =>
  nodes.slice(1).map((node, index) => ({ source: nodes[index].id, target: node.id }));

const blockLabels: Record<string, string> = {
  embed_tokens: '词嵌入', input_ln: '注意力前归一化', self_attn: '自注意力',
  post_ln: '前馈前归一化', mlp: '前馈网络', final_norm: '最终归一化',
  lm_head: '词表打分', loss: '交叉熵',
};

const moduleExplanations: Record<string, string> = {
  embed_tokens: '用词元编号在嵌入表中查一行，得到模型读到这个词元时的初始向量。',
  input_ln: '进入注意力计算前，模型按每个词元向量的均方根调整数值尺度。',
  self_attn: '自注意力（Self-Attention）让每个位置根据与前文的相关程度，汇集自己和前面各位置的信息。',
  post_ln: '进入前馈网络前，模型再次按均方根调整各位置向量的数值尺度。',
  mlp: '前馈网络（MLP）对各位置的向量做非线性变换，提取可以加回原表示的特征。',
  final_norm: '最后一次归一化调整隐藏向量的尺度，为词表打分做准备。',
  lm_head: '词表投影（LM Head）把每个位置的隐藏向量变成一组分数，每个分数对应一个候选词元。',
  loss: '交叉熵（Cross Entropy）根据各位置的词表分数和正确目标计算预测误差，反向时把误差信号传回这些分数。',
};

function moduleNodes(result: TrainingRecord, direction: ModuleDirection) {
  const tape = orderedBackwardOps(result.backward_ops);
  const ordered = direction === 'forward' ? tape.filter(op => op.block !== 'loss').reverse() : tape;
  const nodes: TrainingNode[] = [];
  for (const op of ordered) {
    const id = 'layer-' + op.layer_idx;
    const tensorId = direction === 'forward' ? op.forward_output_tensor_id : op.grad_output_tensor_id;
    const tensor = tensorId ? result.tensors[tensorId] : undefined;
    const node: TrainingNode = {
      id: op.op_id, label: blockLabels[op.block] ?? op.name,
      detail: tensor ? (tensor.shape.length ? tensor.shape.join(' × ') : '标量') : undefined,
      icon: op.block === 'self_attn' ? Waypoints : op.block === 'mlp' ? GitBranch : SquareStack,
      tone: direction === 'forward' ? 'blue' : 'violet', expandable: false,
      explanation: direction === 'backward' ? op.zh_explain : moduleExplanations[op.block] ?? op.zh_explain,
      readout: { kind: 'module', op, direction },
    };
    if (op.layer_idx === null) {
      nodes.push(node);
      continue;
    }
    let layer = nodes.at(-1);
    if (layer?.id !== id) {
      layer = {
        id, label: `第 ${op.layer_idx + 1} 层`, icon: Layers3,
        tone: node.tone, expandable: true, children: [],
        explanation: direction === 'forward' ? '沿前向执行顺序，查看每个模块收到和送出的数值。'
          : '沿反向记录顺序，查看每个模块输出端收到的梯度，以及传回输入端的梯度。',
      };
      nodes.push(layer);
    }
    layer.children!.push(node);
  }
  for (const group of nodes) if (group.children) {
    group.detail = `${group.children.length} 个模块`;
    group.edges = sequence(group.children);
  }
  return nodes;
}

function previewModules(direction: ModuleDirection): TrainingNode[] {
  if (direction === 'forward') return [
    { id: 'model.embed_tokens', label: '词嵌入', detail: '编号变成向量', icon: BookOpen, tone: 'blue',
      explanation: '模型用每个词元的编号查找嵌入表，得到这个位置的初始向量。' },
    { id: 'layers', label: '模型层', detail: '结合上下文', icon: Layers3, tone: 'blue',
      explanation: '注意力从前文汇集信息，前馈网络再加工每个位置的表示。运行后可以逐层查看这些模块。' },
    { id: 'lm_head', label: '词表打分', detail: '每个词元一个分数', icon: ChartColumn, tone: 'blue',
      explanation: '模型用每个位置的隐藏向量算出词表分数（Logits），用来预测这个位置后面的词元。' },
  ];
  return [
    { id: 'loss.cross_entropy', label: '从损失出发', detail: '计算分数的梯度', icon: Target, tone: 'violet',
      explanation: '交叉熵把预测和正确目标的差异变成词表分数的梯度。' },
    { id: 'layers', label: '逐层回传', detail: '逆向穿过模型层', icon: Layers3, tone: 'violet',
      explanation: '每个模块接收输出端的梯度，依据前向运算算出输入端和相关参数的梯度。' },
    { id: 'model.embed_tokens', label: '回到词嵌入', detail: '得到嵌入权重的梯度', icon: BookOpen, tone: 'violet',
      explanation: '梯度传到词嵌入层时，会累加到相应的权重行。随后优化器使用这些梯度调整参数。' },
  ];
}

function lossNodes(result?: TrainingRecord): TrainingNode[] {
  const loss = result?.backward_ops.find(op => op.block === 'loss');
  const nodes: TrainingNode[] = [
    { id: 'scores', label: '词表分数', icon: ChartColumn, tone: 'blue', detail: '模型的预测',
      explanation: '每个位置为词表中的每个候选词元打分。交叉熵使用这些分数计算正确词元的负对数概率。',
      readout: loss && { kind: 'module', direction: 'forward', side: 'input', op: loss } },
    { id: 'targets', label: '正确词元', icon: Target, tone: 'amber', detail: '文本中的下一个词元',
      explanation: '把原句里的下一个词元当作当前目标。原句的最后一个位置没有后续词元，训练时跳过它。',
      readout: { kind: 'loss', field: 'targets' } },
    { id: 'nll', label: '逐位置损失', icon: Scale, tone: 'amber', detail: '比较预测与目标',
      explanation: '模型给正确词元的概率越低，负对数似然（NLL）越大。',
      readout: { kind: 'loss', field: 'nll' } },
    { id: 'total', label: '训练损失', icon: Sigma, tone: 'amber',
      detail: result ? formatScalar(result.total_loss, 4) : '汇总各位置的误差',
      explanation: '交叉熵取各预测位置损失的平均值，再加上模型的辅助损失，得到本步回传的总损失。',
      readout: { kind: 'loss', field: 'total' } },
  ];
  if (result && result.aux_loss !== 0) nodes.push({
    id: 'aux', label: '辅助损失', icon: GitBranch, tone: 'violet', detail: '专家路由',
    explanation: '模型把专家路由的辅助损失加入总损失，使梯度也包含这部分训练目标。',
    readout: { kind: 'loss', field: 'aux' },
  });
  return nodes;
}

const optimizerNodes: TrainingNode[] = [
  { id: 'gradient', label: '裁剪后梯度', icon: SlidersHorizontal, tone: 'violet', detail: '交给优化器',
    explanation: '把全部参数的梯度连起来，量出总长度。超过阈值时，各项按同一比例缩小，再交给 AdamW。',
    readout: { kind: 'optimizer', field: 'gradient' } },
  { id: 'first', label: '一阶动量', icon: TrendingUp, tone: 'mint', detail: '记录梯度方向',
    explanation: '一阶动量（m）是梯度的指数移动平均。本次独立单步追踪从零动量开始。',
    readout: { kind: 'optimizer', field: 'first' } },
  { id: 'second', label: '二阶动量', icon: Activity, tone: 'mint', detail: '记录梯度平方',
    explanation: '二阶动量（v）是梯度平方的指数移动平均。它帮助优化器为每个坐标调整步长。',
    readout: { kind: 'optimizer', field: 'second' } },
  { id: 'old', label: '更新前权重', icon: Binary, tone: 'blue', detail: '本步起点',
    explanation: '模型使用这些权重完成本次前向计算。AdamW 还会依据旧权重计算权重衰减项。',
    readout: { kind: 'optimizer', field: 'old' } },
  { id: 'apply', label: '更新后权重', icon: GitMerge, tone: 'mint', detail: '比较同一坐标',
    explanation: 'AdamW 结合校正后的两个动量和权重衰减项调整权重。逐坐标比较可以看到实际的变化量。',
    readout: { kind: 'optimizer', field: 'apply' } },
];

export function buildTrainingGraph(result?: TrainingRecord): TrainingNode {
  const forward = result ? moduleNodes(result, 'forward') : previewModules('forward');
  const backward = result ? moduleNodes(result, 'backward') : previewModules('backward');
  const loss = lossNodes(result);
  const children: TrainingNode[] = [
    { id: 'forward', label: '前向预测', detail: '从词元到词表分数', tone: 'blue', icon: Waypoints,
      explanation: '箭头表示前向计算的记录顺序。点开模型层，可以继续查看它包含的模块。',
      children: forward, edges: sequence(forward) },
    { id: 'loss', label: '预测损失', detail: '对照下一个词元', tone: 'amber', icon: Target,
      explanation: '词表分数与正确词元在每个位置配对，共同决定本次预测的损失。', children: loss,
      edges: [
        { source: 'scores', target: 'nll' }, { source: 'targets', target: 'nll' }, { source: 'nll', target: 'total' },
        ...(loss.some(node => node.id === 'aux') ? [{ source: 'aux', target: 'total' }] : []),
      ] },
    { id: 'backward', label: '梯度回传', detail: '沿模型反向求梯度', tone: 'violet', icon: RotateCcw,
      explanation: '箭头表示反向记录的顺序。点开一层，可以追踪梯度经过这层各模块时的数值。',
      children: backward, edges: sequence(backward) },
    { id: 'update', label: '权重更新', detail: '用梯度调整参数', tone: 'mint', icon: Combine,
      explanation: '同一份梯度分成两路计算动量，再与原有权重一起决定每个坐标的更新。',
      children: optimizerNodes, edges: [
        { source: 'gradient', target: 'first' }, { source: 'gradient', target: 'second' },
        { source: 'first', target: 'apply' }, { source: 'second', target: 'apply' }, { source: 'old', target: 'apply' },
      ] },
  ];
  return { id: 'training', label: '训练总图', icon: Focus, explanation: '沿箭头读一次训练。点击节点，进入这一步的子图。',
    children, edges: sequence(children) };
}

export function trainingPath(root: TrainingNode, ids: string[]) {
  const path = [root];
  for (const id of ids) {
    const parent = path.at(-1)!;
    const child = parent.children?.find(node => node.id === id) ??
      (id === 'layers' && (parent.id === 'forward' || parent.id === 'backward')
        ? parent.children?.find(node => node.children?.length) : undefined);
    if (!child) break;
    path.push(child);
  }
  return path;
}
