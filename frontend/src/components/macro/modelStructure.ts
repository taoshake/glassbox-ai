import type { OpRecord, TensorRef, TraceSummary } from '../../types/api';
import { buildComputeGraph } from './graphBuilder';
import type { ModelStructure, StructureEdge, StructureKind, StructurePart, StructureStage } from './structureTypes';

type Trace = Pick<TraceSummary, 'ops' | 'tensors'>;
type Config = Record<string, unknown>;
type Caption = { kind: StructureKind; label: string; description: string };

const stages: Record<string, Caption> = {
  embedding: {kind:'embedding', label:'词嵌入', description:'把每个词元的编号换成向量，送进第一层。'},
  final_norm: {kind:'finalNorm', label:'最终归一化', description:'调整最后一层输出向量的尺度，再交给词表投影。'},
  lm_head: {kind:'vocabulary', label:'词表投影', description:'将每个位置的隐藏向量转换成词表里各个候选的分数。'},
  sampling: {kind:'sampling', label:'采样', description:'从末位置的分数得到候选概率，选出本次续写的下一个词元。'},
};
const parts: Record<string, Caption> = {
  input: {kind:'other', label:'层输入', description:'来自前一阶段的隐藏向量同时进入归一化和第一条残差旁路。'},
  inputNorm: {kind:'inputNorm', label:'输入归一化', description:'逐词元调整隐藏向量的尺度，将同一份结果送往查询、键和值三个投影。'},
  query: {kind:'query', label:'查询 Q', description:'把每个词元投影为各头的查询，经过头内归一化并加入位置信息。'},
  key: {kind:'key', label:'键 K', description:'提取用于比对的特征，经过头内归一化和位置旋转，供同组查询头读取。'},
  value: {kind:'value', label:'值 V', description:'提取各位置准备传递的信息，供同组查询头按注意力权重汇总。'},
  position: {kind:'other', label:'旋转位置编码', description:'同一位置的正弦和余弦送往查询与键，编码词元的相对位置。'},
  head: {kind:'head', label:'注意力', description:'通过查询和键计算分数，遮住未来位置，再用得到的注意力概率汇总值。'},
  attentionOutput: {kind:'attentionOutput', label:'多头输出投影', description:'把同一词元各个头的结果拼接在一起，再投影回隐藏向量的宽度。'},
  'after-attention': {kind:'residual', label:'注意力残差相加', description:'将注意力带回的信息加到该位置的原始层输入。'},
  postNorm: {kind:'postNorm', label:'前馈前归一化', description:'调整注意力残差向量的尺度，送入本层的前馈分支。'},
  gate: {kind:'gate', label:'门控分支', description:'投影并计算激活值，决定各个中间分量能通过多少。'},
  up: {kind:'up', label:'上投影', description:'把同一份输入投影到前馈网络的中间空间，与门控分支并行计算。'},
  mix: {kind:'mix', label:'逐项门控', description:'把上投影与门控分支的对应分量相乘。'},
  down: {kind:'down', label:'下投影', description:'把门控后的中间表示压回隐藏向量的宽度。'},
  router: {kind:'router', label:'专家路由', description:'为每个词元对各专家打分，选出参与处理它的专家，并给出它们的权重。'},
  combine: {kind:'combine', label:'专家结果合并', description:'按路由权重合并各专家的输出，并将结果放回对应词元的位置。'},
  'after-ffn': {kind:'residual', label:'前馈残差相加', description:'将前馈分支的更新加回注意力后的向量，得到这一层的输出。'},
};

const attentionParts: Record<string, string> = {
  q_proj:'query', q_norm:'query', rope_q:'query', k_proj:'key', k_norm:'key', rope_k:'key',
  gqa_repeat_k:'key', v_proj:'value', gqa_repeat_v:'value', rope_freqs:'position',
  qk_matmul:'head', qk_scale:'head', causal_mask:'head', softmax_max:'head', softmax_exp:'head',
  softmax_prob:'head', pv_matmul:'head', concat_heads:'attentionOutput', o_proj:'attentionOutput',
};
const ffnParts: Record<string, string> = {
  gate_proj:'gate', sigmoid:'gate', silu:'gate', up_proj:'up', swiglu_mul:'mix', down_proj:'down',
};

function bucket(op: OpRecord): string {
  if (op.block === 'input_layernorm') return 'inputNorm';
  if (op.block === 'post_attention_layernorm') return 'postNorm';
  if (op.op_type === 'residual.add_attn') return 'after-attention';
  if (op.op_type === 'residual.add_mlp') return 'after-ffn';
  if (op.op_type.startsWith('attn.')) return attentionParts[op.op_type.slice(5)] ?? op.op_id;
  if (op.op_type.startsWith('ffn.')) return ffnParts[op.op_type.slice(4)] ?? op.op_id;
  if (op.op_type.startsWith('moe.expert.') && Number.isInteger(op.attributes.expert_idx))
    return 'expert:' + op.attributes.expert_idx;
  if (['moe.router_logits','moe.router_softmax','moe.topk_select'].includes(op.op_type)) return 'router';
  if (op.op_type === 'moe.weighted_combine') return 'combine';
  return op.op_id;
}

function positiveInt(value: unknown) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

function recordedAxis(ops: OpRecord[], tensors: Trace['tensors'], name: string) {
  for (const op of ops) {
    for (const binding of [...op.outputs, ...op.inputs]) {
      const tensor: TensorRef | undefined = tensors[binding.tensor_id];
      const axis = tensor?.axis_names.indexOf(name) ?? -1;
      if (axis >= 0 && positiveInt(tensor.shape[axis])) return tensor.shape[axis];
    }
  }
}

function headCounts(ops: OpRecord[], trace: Trace, config: Config) {
  const attention = ops.filter(op => op.block === 'self_attn');
  const heads = recordedAxis(attention, trace.tensors, 'head') ?? positiveInt(config.num_attention_heads) ?? 0;
  const repeated = attention.find(op => op.op_type === 'attn.gqa_repeat_k' || op.op_type === 'attn.gqa_repeat_v');
  const repetitions = positiveInt(repeated?.attributes.n_rep);
  const fromRepeat = repetitions && heads > 0 && heads % repetitions === 0 ? heads / repetitions : undefined;
  const kvHeads = recordedAxis(attention, trace.tensors, 'kv_head') ?? fromRepeat ??
    positiveInt(config.num_key_value_heads) ?? (config.num_key_value_heads === null ? heads : 0);
  return {heads, kvHeads};
}

function modulePart(id: string, caption: Caption, layer: number | null, members: OpRecord[]): StructurePart {
  const last = members.at(-1);
  return {id, ...caption, layer, opIds: members.map(op => op.op_id), opId: last?.op_id,
    tensorId: last?.outputs[0]?.tensor_id};
}

function layerCaption(layer: number): Caption {
  return {kind:'layer', label:`第 ${layer + 1} 层`,
    description:'注意力汇集上下文，前馈分支加工每个位置的向量。两次更新通过残差连接加回该位置。'};
}

function headPart(layer: number, h: number, heads: number, kvHeads: number, members: OpRecord[]): StructurePart {
  const perGroup = kvHeads > 0 && heads % kvHeads === 0 ? heads / kvHeads : 0;
  const kv = perGroup ? Math.floor(h / perGroup) : undefined;
  const shared = kv !== undefined ? ` 这个头读取第 ${kv + 1} 组键和值。` : '';
  return {...modulePart(`layer:${layer}/head:${h}`,
    {...parts.head, label:`注意力头 ${h + 1}`,description:parts.head.description + shared},layer,members),
    headIndex:h,kvHeadIndex:kv};
}

function expertPart(layer: number, e: number, members: OpRecord[], hasTrace: boolean): StructurePart {
  const description = !hasTrace
    ? `专家编号 ${e}。运行推理后，可以看到它是否收到词元。`
    : members.length ? `专家编号 ${e}。这一分支用自己的门控前馈网络处理本次分配到的词元。`
    : `专家编号 ${e}。本层配有这个专家，这句话的词元均未被路由到它。`;
  return {...modulePart(`layer:${layer}/expert:${e}`, {kind:'expert',label:'专家 ' + e,description}, layer,members), expertIndex:e};
}

function layerContents(stage: StructureStage, ops: OpRecord[], trace: Trace, config: Config) {
  const groups = new Map<string, OpRecord[]>();
  for (const op of ops) {
    const key = bucket(op);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key)!.push(op);
  }
  const id = (key: string) => stage.id + '/' + key;
  const {heads, kvHeads} = headCounts(ops, trace, config);
  const input = groups.get('after-attention')?.[0].inputs.find(item => item.slot === 'lhs') ??
    groups.get('inputNorm')?.[0].inputs[0];
  const layer = stage.layer!;
  const components: StructurePart[] = [];
  if (input) components.push({...modulePart(id('input'),parts.input,layer,[]), tensorId: input.tensor_id});
  const expertIndices = new Set([...groups.keys()].filter(key => key.startsWith('expert:')).map(key => Number(key.slice(7))));
  const routerOps = groups.get('router') ?? [];
  if (routerOps.length) {
    const experts = recordedAxis(routerOps,trace.tensors,'expert') ?? positiveInt(config.num_experts) ?? 0;
    for (let e = 0; e < experts; e++) expertIndices.add(e);
  }
  function addExperts() {
    for (const e of [...expertIndices].sort((a,b) => a-b)) {
      const key = 'expert:' + e;
      const members = groups.get(key) ?? [];
      components.push(expertPart(layer,e,members,true));
    }
  }
  let expertsAdded = false;
  for (const [key, members] of groups) {
    if (key.startsWith('expert:') || key === 'combine') {
      if (!expertsAdded) { addExperts(); expertsAdded = true; }
      if (key.startsWith('expert:')) continue;
    }
    if (key === 'head' && heads > 0) {
      for (let h = 0; h < heads; h++) components.push(headPart(layer,h,heads,kvHeads,members));
      continue;
    }
    const first = members[0];
    components.push(modulePart(id(key), parts[key] ??
      {kind:'other',label:first.display_name,description:first.zh_explain},layer,members));
  }
  if (!expertsAdded) addExperts();
  stage.parts = components;

  // An attention operation computes several heads in one tensor. Expand the
  // two endpoints of an internal edge only for the same head.
  const owners = new Map<string, StructurePart[]>();
  for (const part of components) for (const opId of part.opIds) {
    if (!owners.has(opId)) owners.set(opId, []);
    owners.get(opId)!.push(part);
  }
  const producers = new Map(ops.flatMap(op => op.outputs.map(slot => [slot.tensor_id, op.op_id] as const)));
  const edges = new Map<string, StructureEdge>();
  function link(from: StructurePart, to: StructurePart, kind: StructureEdge['kind']) {
    if (from === to) return;
    const key = from.id + '→' + to.id + '/' + kind;
    if (!edges.has(key)) edges.set(key,{from:from.id,to:to.id,kind});
  }
  const boundary = input ? components[0] : undefined;
  for (const op of ops) {
    const targets = owners.get(op.op_id) ?? [];
    for (const slot of op.inputs) {
      const src = producers.get(slot.tensor_id) ?? (slot.source_tensor_id && producers.get(slot.source_tensor_id));
      const source = src ? owners.get(src) : boundary && (slot.tensor_id === input?.tensor_id || slot.source_tensor_id === input?.tensor_id)
        ? [boundary] : undefined;
      if (!source) continue;
      // Consecutive batched head operations are internal to these same
      // components. Avoid testing every pair of heads for every such edge.
      if (source[0]?.kind === 'head' && targets[0]?.kind === 'head') continue;
      const kind = op.op_type.startsWith('residual.add_') && slot.slot === 'lhs' ? 'residual' : 'flow';
      for (const from of source) for (const to of targets) link(from,to,kind);
    }
  }
  const router = components.find(part => part.kind === 'router');
  const combine = components.find(part => part.kind === 'combine');
  const routerInput = routerOps.find(op => op.op_type === 'moe.router_logits')?.inputs[0];
  const inletProducer = routerInput && (producers.get(routerInput.tensor_id) ??
    (routerInput.source_tensor_id && producers.get(routerInput.source_tensor_id)));
  if (router) for (const expert of components.filter(part => part.kind === 'expert')) {
    link(router,expert,'route');
    // The unused expert remains a real physical branch, with no recorded
    // activation, weight snapshot or contribution to the current sentence.
    if (!expert.opIds.length) {
      if (inletProducer) for (const inlet of owners.get(inletProducer) ?? []) link(inlet,expert,'flow');
      if (combine) link(expert,combine,'flow');
    }
  }
  stage.edges = [...edges.values()];
}

export function buildModelStructure(trace: Trace, config: Config = {}): ModelStructure {
  const macro = buildComputeGraph(trace,'macro');
  const locations: ModelStructure['opLocation'] = new Map();
  const result = macro.nodes.map(node => {
    const global = stages[node.op.block];
    const caption: Caption = node.layer !== null
      ? layerCaption(node.layer)
      : global ?? {kind:'other',label:node.title,description:node.op.zh_explain};
    const stage: StructureStage = {...modulePart(node.id,caption,node.layer,node.ops),parts:[],edges:[]};
    if (node.layer !== null) layerContents(stage,node.ops,trace,config);
    for (const opId of stage.opIds) locations.set(opId,{stageId:stage.id});
    for (const part of stage.parts) for (const opId of part.opIds) {
      if (!locations.get(opId)?.partId) locations.set(opId,{stageId:stage.id,partId:part.id});
    }
    return stage;
  });
  return {hasTrace:true, stages:result, edges:macro.edges.map(edge => ({from:edge.source,to:edge.target,
    kind:edge.residual ? 'residual' : 'flow'})), opLocation:locations, ...headCounts(trace.ops,trace,config)};
}

/** The MiniMind layer's fixed wiring. No operator IDs or tensor snapshots exist
 * until the model is run. Use the same module IDs as the trace-derived cutaway. */
function configuredLayer(layer: number, heads: number, kvHeads: number, experts: number): StructureStage {
  const stageId = 'layer:' + layer;
  const part = (key: string) => modulePart(stageId + '/' + key,parts[key],layer,[]);
  const components = ['input','inputNorm','query','key','value','position'].map(part);
  const edges: StructureEdge[] = [];
  function link(from: string, to: string, kind: StructureEdge['kind'] = 'flow') {
    edges.push({from:stageId+'/'+from, to:stageId+'/'+to, kind});
  }
  link('input','inputNorm');
  for (const projection of ['query','key','value']) link('inputNorm',projection);
  link('position','query');
  link('position','key');
  for (let h = 0; h < heads; h++) {
    const key = 'head:' + h;
    components.push(headPart(layer,h,heads,kvHeads,[]));
    for (const source of ['query','key','value']) link(source,key);
    link(key,'attentionOutput');
  }
  components.push(...['attentionOutput','after-attention','postNorm'].map(part));
  link('attentionOutput','after-attention');
  link('input','after-attention','residual');
  link('after-attention','postNorm');
  if (experts > 0) {
    components.push(part('router'));
    link('postNorm','router');
    for (let e=0; e<experts; e++) {
      const key = 'expert:' + e;
      components.push(expertPart(layer,e,[],false));
      link('postNorm',key);
      link('router',key,'route');
      link(key,'combine');
    }
    components.push(part('combine'));
    link('router','combine');
    link('combine','after-ffn');
  } else {
    components.push(...['gate','up','mix','down'].map(part));
    link('postNorm','gate');
    link('postNorm','up');
    link('gate','mix');
    link('up','mix');
    link('mix','down');
    link('down','after-ffn');
  }
  components.push(part('after-ffn'));
  link('after-attention','after-ffn','residual');
  return {...modulePart(stageId,layerCaption(layer),layer,[]),parts:components,edges};
}

export function buildConfiguredStructure(config: Config): ModelStructure | undefined {
  const layers = positiveInt(config.num_hidden_layers), heads = positiveInt(config.num_attention_heads);
  const kvHeads = config.num_key_value_heads === null ? heads : positiveInt(config.num_key_value_heads);
  const experts = config.use_moe === true ? positiveInt(config.num_experts) : 0;
  if (!layers || !heads || !kvHeads || heads % kvHeads !== 0 ||
      typeof config.use_moe !== 'boolean' || experts === undefined) return;
  const stage = (key: string): StructureStage => ({...modulePart('stage:'+key,stages[key],null,[]),parts:[],edges:[]});
  const nodes = [stage('embedding'), ...Array.from({length:layers},(_, i) => configuredLayer(i,heads,kvHeads,experts)),
    stage('final_norm'), stage('lm_head'), stage('sampling')];
  return {hasTrace:false,stages:nodes,heads,kvHeads,opLocation:new Map(),
    edges:nodes.slice(1).map((node,i)=>({from:nodes[i].id,to:node.id,kind:'flow'}))};
}
