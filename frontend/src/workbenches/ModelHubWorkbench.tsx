/// <reference types="vite/client" />
import { AdvancedHeading } from '../components/common/AdvancedHeading';
import { SECTION_GUIDES } from '../content/principleGuides';
import modelGalleryArt from '../assets/illustrations/model-gallery.jpg';
import { useState } from 'react';
import { Boxes, Database, Play, SlidersHorizontal } from 'lucide-react';
import { useAppStore } from '../store/useAppStore';
import type { LoadRequest, ModelPreset, ModelSummary } from '../types/api';
import styles from '../components/params/ModelHub.module.css';

const dimensions = {
  hidden_size: '隐藏维度',
  num_hidden_layers: '解码器层数',
  num_attention_heads: '注意力头数',
  num_key_value_heads: '键值头数',
  intermediate_size: '前馈中间维度',
  num_experts: '专家总数',
  num_experts_per_tok: '每词元激活专家数',
} as const;

type Dimension = keyof typeof dimensions;
export type ArchitectureConfig = Record<Dimension, number> & {
  rope_theta: number;
  use_moe: boolean;
  inference_rope_scaling: boolean;
  tie_word_embeddings: boolean;
};

const denseFields: Dimension[] = [
  'hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'intermediate_size',
];
const expertFields: Dimension[] = ['num_experts', 'num_experts_per_tok'];
const count = new Intl.NumberFormat('zh-CN');
const mib = new Intl.NumberFormat('zh-CN', { maximumFractionDigits: 2 });

function architectureFromPreset({ config }: ModelPreset): ArchitectureConfig {
  const numeric = (key: string) => typeof config[key] === 'number' ? config[key] : NaN;
  return {
    hidden_size: numeric('hidden_size'),
    num_hidden_layers: numeric('num_hidden_layers'),
    num_attention_heads: numeric('num_attention_heads'),
    num_key_value_heads: config.num_key_value_heads === null
      ? numeric('num_attention_heads') : numeric('num_key_value_heads'),
    intermediate_size: numeric('intermediate_size'),
    num_experts: numeric('num_experts'),
    num_experts_per_tok: numeric('num_experts_per_tok'),
    rope_theta: numeric('rope_theta'),
    use_moe: config.use_moe === true,
    inference_rope_scaling: config.inference_rope_scaling === true,
    tie_word_embeddings: config.tie_word_embeddings === true,
  };
}

export function validateArchitecture(config: ArchitectureConfig): string[] {
  const errors: string[] = [];
  const positiveInteger = (value: number) => Number.isSafeInteger(value) && value > 0;
  const fields = config.use_moe ? [...denseFields, ...expertFields] : denseFields;
  for (const field of fields) {
    if (!positiveInteger(config[field])) errors.push(`${dimensions[field]}必须是正整数。`);
  }
  const { hidden_size: width, num_attention_heads: heads, num_key_value_heads: kvHeads } = config;
  if (positiveInteger(width) && positiveInteger(heads)) {
    if (width % heads !== 0) errors.push('隐藏维度必须能被注意力头数整除。');
    else if ((width / heads) % 2 !== 0) errors.push('旋转位置编码要求每个注意力头的维度为偶数。');
  }
  if (positiveInteger(heads) && positiveInteger(kvHeads) && heads % kvHeads !== 0) {
    errors.push('注意力头数必须能被键值头数整除。');
  }
  if (config.use_moe && config.num_experts_per_tok > config.num_experts) {
    errors.push('每词元激活专家数不能超过专家总数。');
  }
  if (!Number.isFinite(config.rope_theta) || config.rope_theta <= 0) {
    errors.push('旋转位置编码基数必须是有限的正数。');
  } else if (config.inference_rope_scaling && config.rope_theta === 1) {
    errors.push('启用 YaRN 时，旋转位置编码基数不能等于 1。');
  }
  return errors;
}

type LoadModel = (request: LoadRequest) => Promise<void>;
type LoadFailure = {source:string; message:string};

function PresetMatrix({ presets, pending, onLoad, failure }: {
  presets: ModelPreset[]; pending: string | null; onLoad: LoadModel; failure?:LoadFailure;
}) {
  return <section className={`panel ${styles.panel}`}>
    <h2><Boxes size={18} aria-hidden="true" /> 选择模型 <small>加载后可在模型菜单中切换</small></h2>
    {presets.length ? <>
      <div className={styles.scroll}>
        <table className={styles.presets}>
          <thead><tr><th>模型与用途</th><th>架构</th><th>总参数</th><th>每个词元用到的参数</th><th>权重显存估算</th><th>操作</th></tr></thead>
          <tbody>{presets.map(preset => <tr key={preset.preset}>
            <th scope="row"><strong>{preset.preset}</strong><small>{preset.recommended_use}</small></th>
            <td data-label="架构"><span className={styles.family} data-experts={preset.config.use_moe === true}>
              {preset.config.use_moe ? '混合专家 (MoE)' : '稠密 (Dense)'}</span>
              <small>{String(preset.config.num_hidden_layers)} 层 · 每层 {String(preset.config.num_attention_heads)} 个头</small>
            </td>
            <td data-label="总参数">{count.format(preset.total_params)}</td>
            <td data-label="每词元激活"><div className={styles.fraction}>
              {count.format(preset.active_params)}
              <div className={styles.track} aria-hidden="true">
                <div style={{width: `${100 * preset.active_params / preset.total_params}%`}} />
              </div>
            </div></td>
            <td data-label="显存估算">{mib.format(preset.total_params * Float32Array.BYTES_PER_ELEMENT / 2 ** 20)} MiB</td>
            <td><button type="button" aria-label={`加载预设 ${preset.preset}`} disabled={pending !== null}
              onClick={() => void onLoad({ preset: preset.preset })}>
              {pending === preset.preset ? '加载中…' : failure?.source===preset.preset ? '重新加载' : '加载预设'}
            </button>
            {failure?.source===preset.preset && <p className={styles.loadError} role="alert">{failure.message}</p>}
            </td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className={styles.note}>蓝条表示每个词元用到的参数占该模型总参数的比例。显存按每个权重 4 字节估算，运行时还需空间保存中间结果。</p>
    </> : <p className={styles.note}>暂无可用预设。</p>}
  </section>;
}

function NumericField({ label, name, value, onChange, positive = true, whole = true }: {
  label: string; name: string; value: number; onChange: (value: number) => void;
  positive?: boolean; whole?: boolean;
}) {
  return <label className={styles.field}>
    <span>{label}</span>
    <input type="number" name={name} title={name} value={Number.isFinite(value) ? value : ''}
      min={positive && whole ? 1 : undefined} step={whole ? 1 : 'any'} required
      onChange={event => onChange(event.currentTarget.valueAsNumber)} />
  </label>;
}

function ArchitectureBuilder({ presets, pending, onLoad, error }: {
  presets: ModelPreset[]; pending: string | null; onLoad: LoadModel; error?:string;
}) {
  const initial = presets.find(preset => preset.preset === 'minimind-micro') ?? presets[0];
  const [base, setBase] = useState(initial.preset);
  const [config, setConfig] = useState(() => architectureFromPreset(initial));
  const [seed, setSeed] = useState(42);
  const [device, setDevice] = useState('auto');
  const [checkpoint, setCheckpoint] = useState('');
  const errors = validateArchitecture(config);
  if (!Number.isSafeInteger(seed)) errors.push('随机种子必须是可精确表示的整数。');

  function update<Key extends keyof ArchitectureConfig>(key: Key, value: ArchitectureConfig[Key]) {
    setConfig(current => ({ ...current, [key]: value }));
  }

  function numberField(key: Dimension) {
    return <NumericField key={key} name={key} label={dimensions[key]} value={config[key]}
      onChange={value => update(key, value)} />;
  }

  function submit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (errors.length || pending !== null) return;
    const { num_experts, num_experts_per_tok, ...shared } = config;
    void onLoad({
      preset: base,
      name: `自定义 MiniMind · ${config.num_hidden_layers} 层 × ${config.hidden_size} 维`,
      config_overrides: config.use_moe ? { ...shared, num_experts, num_experts_per_tok } : shared,
      seed, device, checkpoint_path: checkpoint.trim() || null,
    });
  }

  return <section className={`panel ${styles.panel}`}>
    <h2><SlidersHorizontal size={18} aria-hidden="true" /> 自定义结构编辑器 <small>Architecture Builder</small></h2>
    <form className={styles.form} onSubmit={submit} noValidate>
      <label className={styles.field}>
        基础预设
        <select value={base} onChange={event => {
          const preset = presets.find(item => item.preset === event.target.value);
          if (preset) { setBase(preset.preset); setConfig(architectureFromPreset(preset)); }
        }}>{presets.map(item => <option key={item.preset}>{item.preset}</option>)}</select>
      </label>
      <fieldset><legend>解码器 (Decoder)</legend>
        <div className={styles.fields}>{denseFields.map(numberField)}
          <NumericField name="rope_theta" label="旋转位置编码基数 (RoPE θ)" value={config.rope_theta}
            whole={false} onChange={value => update('rope_theta', value)} />
        </div>
        <label className={styles.check}><input name="inference_rope_scaling" type="checkbox"
          checked={config.inference_rope_scaling} onChange={event => update('inference_rope_scaling', event.target.checked)} />
          推理时扩展上下文 (YaRN)</label>
        <label className={styles.check}><input name="tie_word_embeddings" type="checkbox"
          checked={config.tie_word_embeddings} onChange={event => update('tie_word_embeddings', event.target.checked)} />
          共享词嵌入与输出层权重</label>
        <p className={styles.note}>
          {config.tie_word_embeddings ? '输入查表和输出打分共用一张权重表。' : '输入查表与输出打分分别使用一张权重表，总参数会增加。'}
          {config.inference_rope_scaling && ' YaRN 会调整位置编码的频率，适合研究长文本中的相对位置。'}
        </p>
      </fieldset>
      <fieldset><legend>专家路由 (MoE)</legend>
        <label className={styles.check}><input type="checkbox" name="use_moe" checked={config.use_moe}
          onChange={event => update('use_moe', event.target.checked)} /> 启用混合专家</label>
        {config.use_moe && <div className={styles.fields}>{expertFields.map(numberField)}</div>}
        <p className={styles.note}>{config.use_moe
          ? '每个位置先给所有专家打分，再由选中的专家分别处理。激活专家越多，每个词元要做的计算越多。'
          : '当前每层使用一个前馈网络。启用后可以观察不同词元如何分配给专家。'}</p>
      </fieldset>
      <fieldset><legend>加载设置</legend>
        <div className={styles.fields}>
          <NumericField name="seed" label="随机种子 (Seed)" value={seed} positive={false} onChange={setSeed} />
          <label className={styles.field}>计算设备
            <select name="device" value={device} onChange={event => setDevice(event.target.value)}>
              <option value="auto">自动选择 (auto)</option><option value="cuda">GPU (CUDA)</option><option value="cpu">CPU</option>
            </select>
          </label>
        </div>
        <label className={styles.field}>本地权重路径（可选）
          <input name="checkpoint_path" placeholder=".pth 或 .safetensors 文件的后端本地路径"
            value={checkpoint} onChange={event => setCheckpoint(event.target.value)} />
        </label>
        <p className={styles.note}>{checkpoint.trim()
          ? '文件需要在运行后端的电脑上，结构和权重尺寸须与此处的设置匹配。'
          : '留空时从随机权重开始。对比配置时可固定种子，方便重复实验。'}</p>
      </fieldset>
      {errors.length > 0 && <ul className={styles.errors} aria-live="polite">
        {errors.map(message => <li key={message}>{message}</li>)}
      </ul>}
      {error && <p role="alert" className={styles.loadError}>上次加载失败。{error}。请检查上方设置后重试。</p>}
      <button className="primary" type="submit" disabled={errors.length > 0 || pending !== null}>
        {pending === 'custom' ? '正在创建模型…' : error ? '按当前设置重试加载' : '创建并加载模型'}
      </button>
    </form>
  </section>;
}

const breakdownNames: Record<string, string> = {
  embedding: '词嵌入', attention: '注意力', normalization: '归一化',
  router: '专家路由', feed_forward: '前馈网络', lm_head: '输出层',
};

function ModelInstance({ model, instance, active, tracing, loading }: {
  model: ModelSummary; instance: number; active: boolean; tracing: boolean; loading: boolean;
}) {
  const setModel = useAppStore(state => state.setModel);
  const runForwardTrace = useAppStore(state => state.runForwardTrace);
  const jump = useAppStore(state => state.jumpToWorkbench);
  const recorded = useAppStore(state => state.activeTrace?.model_id === model.model_id);
  const entries = Object.entries(model.param_count_breakdown);
  const status = (model.training_steps ?? 0) > 0
    ? `✓ 已训练 ${model.training_steps} 步${model.trained_corpus ? ` · ${model.trained_corpus}` : ''}`
    : model.weight_origin === 'checkpoint' ? '已载入权重文件'
    : model.weight_origin === 'random' ? '未训练 · 随机权重' : '权重来源未知';
  return <article className={styles.instance} data-active={active}>
    <div className={styles.instanceTitle}>
      <span className={styles.badge} title={model.model_id}>#{instance}</span><h3 title={model.model_id}>{model.name}</h3>{active && <span>当前激活</span>}
    </div>
    <span className={styles.badge}>{status}</span>
    <dl className={styles.metrics}>
      <div><dt>设备</dt><dd>{model.device.toUpperCase()}</dd></div>
      <div><dt>总参数</dt><dd>{count.format(model.total_params)}</dd></div>
      <div><dt>激活参数</dt><dd>{count.format(model.active_params)}</dd></div>
    </dl>
    <details key={String(active)} open={active}>
      <summary>参数量拆解</summary>
      {entries.length ? <ul className={styles.breakdown} aria-label="各模块占模型总参数的比例">
        {entries.map(([group, value]) => <li key={group}>
          <span>{breakdownNames[group] ?? group}</span>
          <div className={styles.track} aria-hidden="true"><div
            style={{ width: model.total_params > 0 ? `${100 * value / model.total_params}%` : '0%' }} /></div>
          <span>{count.format(value)}</span>
        </li>)}
      </ul> : <p className={styles.note}>暂无模块参数统计。</p>}
    </details>
    <div className={styles.instanceActions}>
      {!active && <button type="button" disabled={loading} onClick={() => setModel(model.model_id)}>切换模型</button>}
      <button type="button" disabled={loading || tracing} onClick={() => {
        if (!active) setModel(model.model_id);
        void runForwardTrace();
      }}><Play size={13} aria-hidden="true" /> {tracing && active ? '追踪中…' : active ? '运行追踪' : '切换并追踪'}</button>
      {active && recorded && !tracing && <button type="button" onClick={()=>jump('stepper')}>打开推理记录 →</button>}
    </div>
  </article>;
}

export default function ModelHubWorkbench() {
  const presets = useAppStore(state => state.presets);
  const models = useAppStore(state => state.models);
  const active = useAppStore(state => state.activeModelId);
  const tracing = useAppStore(state => state.loadingTrace);
  const loadModel = useAppStore(state => state.loadModel);
  const [pending, setPending] = useState<string | null>(null);
  const [loaded, setLoaded] = useState<string>();
  const [failure,setFailure] = useState<LoadFailure>();

  async function load(request: LoadRequest) {
    if (pending !== null) return;
    const source=request.config_overrides ? 'custom' : request.preset!;
    setPending(source);
    setLoaded(undefined);
    setFailure(undefined);
    try {
      let failureMessage: string | undefined;
      await loadModel(request,message=>{failureMessage=message;});
      if (failureMessage) setFailure({source,message:failureMessage});
      else setLoaded(useAppStore.getState().activeModelId ?? undefined);
    } finally { setPending(null); }
  }

  return <main className={styles.hub}>
    <AdvancedHeading
      title="模型与权重中心"
      subtitle="初次体验可选 minimind-micro。想观察专家怎样分工，试试下方的 MoE 模型。"
      guide={SECTION_GUIDES.tool_models}
      illustration={modelGalleryArt}
      icon={Boxes}
    />
    {loaded && loaded===active && <p className={styles.loaded} role="status">
      已加载「{models.find(model=>model.model_id===loaded)?.name}」。在推理页输入一句话，就能查看它经过各层的变化。
      <button type="button" onClick={()=>useAppStore.getState().jumpToWorkbench('stepper')}>去推理 →</button>
    </p>}
    <PresetMatrix presets={presets} pending={pending} onLoad={load} failure={failure}/>
    <div className={styles.columns}>
      {presets.length > 0 && <ArchitectureBuilder presets={presets} pending={pending} onLoad={load}
        error={failure?.source==='custom' ? failure.message : undefined}/>}
      <section className={`panel ${styles.panel}`}>
        <h2><Database size={18} aria-hidden="true" /> 已加载模型 <small>{models.length} 个实例</small></h2>
        <div className={styles.instances}>{models.map((model, index) => <ModelInstance instance={index + 1} key={model.model_id} model={model}
          active={model.model_id === active} tracing={tracing} loading={pending !== null} />)}</div>
        {!models.length && <p className={styles.note}>加载预设或创建自定义模型后，可在这里切换实例并运行追踪。</p>}
      </section>
    </div>
  </main>;
}
