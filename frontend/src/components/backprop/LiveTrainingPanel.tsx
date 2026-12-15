import { useEffect, useRef, useState, type FormEvent } from 'react';
import { ArrowRight, ChartNoAxesCombined, ChevronDown, CirclePause, CircleStop, FastForward, Play, Settings2, StepForward } from 'lucide-react';
import { create } from 'zustand';
import { extendedApi } from '../../api/extended';
import { useAppStore } from '../../store/useAppStore';
import type { CorpusInfo, TrainingSessionRequest, TrainingSessionSummary, TrainingStepMetric } from '../../types/extended';
import { CheckpointTimeMachine } from './CheckpointTimeMachine';
import { LiveMetricsChart } from './LiveMetricsChart';
import { SectionPrincipleStrip } from '../common/PrincipleCard';
import { SECTION_GUIDES } from '../../content/principleGuides';
import trainingFlowArt from '../../assets/illustrations/training-flow.jpg';
import styles from './LiveTraining.module.css';

type SessionView = Omit<TrainingSessionSummary, 'snapshots'> & { snapshotSteps: number[] };
type ModelChoice = NonNullable<TrainingSessionRequest['preset']> | 'current';

export function trainingViewFromSummary({ snapshots, ...summary }: TrainingSessionSummary): SessionView {
  return { ...summary, snapshotSteps: snapshots.map(snapshot => snapshot.step) };
}

// A socket starts by replaying the full server history, including manual steps.
export function appendTrainingMetric(session: SessionView, metric: TrainingStepMetric): SessionView {
  if (metric.step <= (session.latest?.step ?? 0)) return session;
  return {
    ...session, latest: metric,
    steps: [...session.steps, metric.step], losses: [...session.losses, metric.loss],
    lrs: [...session.lrs, metric.lr], grad_norms: [...session.grad_norms, metric.grad_norm],
    samples: [...session.samples, metric.sample_text],
    snapshotSteps: metric.snapshot_saved ? [...session.snapshotSteps, metric.step] : session.snapshotSteps,
  };
}

// A server-side training run continues when another workbench is open.
const useTraining = create<{ session: SessionView | null; pending: boolean; error: string | null }>(() => ({
  session: null, pending: false, error: null,
}));
let commandVersion = 0;
const errorMessage = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);
const acceptSummary = (summary: TrainingSessionSummary) => useTraining.setState({ session: trainingViewFromSummary(summary) });

async function runCommand(request: () => Promise<TrainingSessionSummary>, existingSessionId?: string) {
  if (useTraining.getState().pending) return;
  commandVersion++;
  useTraining.setState({ pending: true, error: null });
  try {
    acceptSummary(await request());
  } catch (reason) {
    useTraining.setState({ error: errorMessage(reason) });
    if (existingSessionId) {
      // A timed-out command may already have advanced the model. Read before retrying.
      try { acceptSummary(await extendedApi.getTrainingSession(existingSessionId)); }
      catch { /* Keep the original command error visible. */ }
    }
  } finally {
    useTraining.setState({ pending: false });
  }
}

function validMetric(value: unknown): value is TrainingStepMetric {
  if (typeof value !== 'object' || value === null) return false;
  const row = value as Partial<TrainingStepMetric>;
  return Number.isSafeInteger(row.step) && [row.loss, row.lr, row.grad_norm, row.tokens_per_sec].every(Number.isFinite)
    && typeof row.sample_text === 'string' && typeof row.snapshot_saved === 'boolean';
}

function useTrainingStream(sessionId: string | undefined, running: boolean) {
  const [transport, setTransport] = useState('');
  const [pollError, setPollError] = useState('');
  const version = commandVersion;
  useEffect(() => {
    if (!sessionId || !running) return;
    let active = true;
    let polling = false;
    let timer: number | undefined;
    let socket: WebSocket | undefined;
    const current = () => active && version === commandVersion;
    const closeSocket = () => {
      if (!socket) return;
      socket.onmessage = socket.onclose = socket.onerror = socket.onopen = null;
      socket.close();
    };
    async function poll() {
      if (!current()) return;
      try {
        const summary = await extendedApi.getTrainingSession(sessionId!);
        if (!current()) return;
        acceptSummary(summary);
        setPollError('');
        if (summary.status !== 'running') return;
      } catch (reason) {
        if (!current()) return;
        setPollError(errorMessage(reason));
      }
      timer = window.setTimeout(poll, 1000);
    }
    function fallback() {
      if (!current() || polling) return;
      polling = true;
      closeSocket();
      setTransport('轮询同步');
      void poll();
    }
    setTransport('正在连接实时推流…');
    setPollError('');
    try {
      socket = new WebSocket(extendedApi.trainWsUrl(sessionId));
      socket.onopen = () => { if (current()) setTransport('实时推流已连接'); };
      socket.onmessage = event => {
        if (!current()) return;
        let row: unknown;
        try { row = JSON.parse(event.data); } catch { fallback(); return; }
        const session = useTraining.getState().session;
        if (!session || session.session_id !== sessionId) return;
        if (!validMetric(row) || row.step > (session.latest?.step ?? 0) + 1) { fallback(); return; }
        const next = appendTrainingMetric(session, row);
        if (next !== session) useTraining.setState({ session: next });
      };
      socket.onerror = fallback;
      // The backend also closes the socket on completion. Read its final status.
      socket.onclose = fallback;
    } catch { fallback(); }
    return () => {
      active = false;
      window.clearTimeout(timer);
      closeSocket();
    };
  }, [sessionId, running, version]);
  return running ? { transport, pollError } : { transport: '', pollError: '' };
}

function TrainingConfig({ locked,sessionId }: { locked: boolean;sessionId?:string }) {
  const activeModel = useAppStore(state => state.models.find(model => model.model_id === state.activeModelId));
  const presets = useAppStore(state => state.presets);
  const [modelChoice, setModelChoice] = useState<ModelChoice>('minimind-micro');
  const [corpusId, setCorpusId] = useState('seasons');
  const [corpora, setCorpora] = useState<CorpusInfo[]>([]);
  const [catalogError, setCatalogError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [expanded,setExpanded] = useState(!sessionId);
  const advanced = useRef<HTMLDetailsElement>(null);
  useEffect(() => { setExpanded(!sessionId); },[sessionId]);
  useEffect(() => {
    let active = true;
    setCatalogError('');
    extendedApi.corpora().then(result => { if (active) setCorpora(result); })
      .catch((reason: unknown) => { if (active) setCatalogError(errorMessage(reason)); });
    return () => { active = false; };
  }, [attempt]);

  const custom = corpusId === 'custom';
  const corpus = corpora.find(item => item.corpus_id === corpusId);
  const model = modelChoice === 'current' ? activeModel : presets.find(preset => preset.preset === modelChoice);
  const layers = model?.config.num_hidden_layers;
  const context = model?.config.max_position_embeddings;
  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (locked || (!custom && !corpus) || (modelChoice === 'current' && !activeModel)) return;
    const data = new FormData(event.currentTarget);
    const number = (key: string) => Number(data.get(key));
    const customText = String(data.get('custom_text') ?? '');
    const prompt = String(data.get('sample_prompt') ?? '');
    if (number('lr') <= 0 || !prompt.trim() || (custom && !customText.trim())) {
      useTraining.setState({ error: '学习率须大于零，续写提示词与语料须包含文本。' });
      return;
    }
    const body: TrainingSessionRequest = {
      ...(modelChoice === 'current' ? { model_id: activeModel!.model_id } : { preset: modelChoice, device: 'auto' }),
      ...(custom ? { custom_text: customText } : { corpus_id: corpusId }),
      lr: number('lr'), batch_size: number('batch_size'), seq_len: number('seq_len'),
      total_steps: number('total_steps'), snapshot_interval: number('snapshot_interval'),
      sample_prompt: prompt, snapshot_layer: number('snapshot_layer') - 1,
    };
    void runCommand(() => extendedApi.createTrainingSession(body));
  }

  return <form className={`panel ${styles.config}`} onSubmit={submit} onInvalidCapture={event=>{
    if (advanced.current?.contains(event.target as Node)) advanced.current.open = true;
  }}>
    {sessionId ? <button className={styles.edit} type="button" aria-expanded={expanded}
      onClick={()=>setExpanded(open=>!open)}><Settings2 size={16}/>新建训练会话<ChevronDown size={15}/></button>
      : <h3>选择要学习的文本</h3>}
    <div hidden={!expanded}>
    <fieldset disabled={locked} className={styles.fields}>
      <label>训练模型<select className={styles.modelSelect} value={modelChoice} onChange={event => setModelChoice(event.target.value as ModelChoice)}>
        <option value="minimind-micro">新建 minimind-micro</option><option value="minimind-lab">新建 minimind-lab</option>
        <option value="current" disabled={!activeModel}>复用当前模型{activeModel && ' · ' + activeModel.name}</option>
      </select></label>
      <label>训练语料<select value={corpusId} onChange={event => setCorpusId(event.target.value)}>
        {!corpora.length && <option value="seasons" disabled>{catalogError ? '语料列表加载失败' : '正在读取语料…'}</option>}
        {corpora.map(item => <option value={item.corpus_id} key={item.corpus_id}>{item.name}</option>)}
        <option value="custom">自定义语料</option>
      </select></label>
      <label>续写提示词<input name="sample_prompt" defaultValue="春" required /></label>
      <label>总训练步数<input name="total_steps" type="number" min={1} max={10000} defaultValue={120} required /></label>
      {custom && <label className={styles.wide}>自定义训练文本<textarea name="custom_text" rows={3} required placeholder="粘贴用于训练的语料" /></label>}
    </fieldset>
    {corpus && <p className={styles.corpus}><small>语料预览</small>{corpus.text}</p>}
    <details className={styles.advanced} ref={advanced}>
      <summary>学习率、批大小与快照设置</summary>
      <fieldset disabled={locked} className={styles.fields}>
      <label>学习率 (LR)<input name="lr" type="number" min={0} step="any" defaultValue={0.001} required /></label>
      <label>批大小 (Batch Size)<input name="batch_size" type="number" min={1} max={64} defaultValue={2} required /></label>
      <label>序列长度<input name="seq_len" type="number" min={2} max={typeof context === 'number' ? Math.min(context - 1, 512) : 512} defaultValue={16} required /></label>
      <label>快照间隔（步）<input name="snapshot_interval" type="number" min={1} defaultValue={10} required /></label>
      <label>保存快照的层{typeof layers === 'number' ? `（1–${layers} 层）` : '（从第 1 层起）'}<input name="snapshot_layer" type="number" min={1} max={typeof layers === 'number' ? layers : undefined} defaultValue={1} required /></label>
      </fieldset>
      <p className={styles.muted}>每步随机抽取“批大小”段文本。每段包含“序列长度”个预测位置和最后一个目标词元，读到语料末尾会从头接着取。选定层的快照按间隔保存，完成最后一步时也会保存。</p>
    </details>
    {catalogError && <div role="alert">{catalogError} <button type="button" onClick={() => setAttempt(value => value + 1)}>重新读取语料</button></div>}
    <p className={styles.muted}>{modelChoice === 'current' ? '训练会直接改动选中的模型。' : '将新建独立模型。'}同一会话保留动量，可以暂停后继续。点「停止」会结束本次会话。</p>
    <button className="primary" type="submit" disabled={locked || (!custom && !corpus) || (modelChoice === 'current' && !activeModel)}>创建训练会话<ArrowRight size={15}/></button>
    </div>
  </form>;
}

const statusLabels: Record<TrainingSessionSummary['status'], string> = {
  paused: '已暂停', running: '正在训练', completed: '训练完成', stopped: '已停止', failed: '训练中断',
};

export function LiveTrainingPanel() {
  const { session, pending, error } = useTraining();
  const sessionId = session?.session_id;
  const health = useAppStore(state => state.health);
  const openInference = useAppStore(state => state.openModelInference);
  const refreshModels = useAppStore(state => state.refreshModels);
  const modelName = useAppStore(state => state.models.find(model => model.model_id === session?.model_id)?.name);
  const [opening, setOpening] = useState(false);
  const running = session?.status === 'running';
  const paused = session?.status === 'paused';
  const { transport, pollError } = useTrainingStream(sessionId, running && !pending);
  const step = session?.latest?.step ?? 0;
  useEffect(() => {
    let active = true;
    if (sessionId && step > 0 && !running) void refreshModels().catch(reason => {
      if (active) useTraining.setState({error: '模型列表刷新失败：' + errorMessage(reason)});
    });
    return () => { active = false; };
  }, [sessionId, step, running, refreshModels]);
  useEffect(() => {
    const stored = useTraining.getState();
    const version = commandVersion;
    let active = true;
    if (stored.session && !stored.pending) {
      extendedApi.getTrainingSession(stored.session.session_id).then(summary => {
        if (active && version === commandVersion) {
          const latest = useTraining.getState().session?.latest?.step ?? 0;
          if ((summary.latest?.step ?? 0) >= latest) acceptSummary(summary);
        }
      }).catch((reason: unknown) => {
        if (active && version === commandVersion) useTraining.setState({ error: errorMessage(reason) });
      });
    }
    return () => { active = false; };
  }, []);
  function advance(n: number) {
    if (sessionId) void runCommand(() => extendedApi.stepTrainingSession(sessionId, n), sessionId);
  }
  function control(action: 'start' | 'pause' | 'stop') {
    if (sessionId) void runCommand(() => extendedApi.controlTrainingSession(sessionId, action), sessionId);
  }
  const total = session?.config.total_steps;
  const device = session?.device;
  const deviceLabel = (device === 'cuda' || device === 'cuda:0') && health?.gpu_name ? health.gpu_name + ' · ' + device : device;
  const gpuTraining = session ? session.device.startsWith('cuda') : health?.cuda_available;
  async function inspectTrainedModel() {
    if (!session || !step || running || pending || opening) return;
    setOpening(true);
    try {
      const prompt = session.config.sample_prompt;
      await openInference(session.model_id, typeof prompt === 'string' ? prompt : undefined);
    } catch (reason) {
      useTraining.setState({ error: errorMessage(reason) });
    } finally {
      setOpening(false);
    }
  }
  return <div className={styles.layout}>
    <TrainingConfig sessionId={sessionId} locked={pending || opening || (running && !pollError)} />
    {session && <section className={`panel ${styles.runControl}`} aria-label="训练控制">
      <div className={styles.heading}>
        <h3><ChartNoAxesCombined size={18}/>{paused && !step ? '等待开始' : statusLabels[session.status]}</h3>
        <span className={styles.muted} title={session.model_id}>{modelName ?? (typeof session.config.preset === 'string' ? session.config.preset : '本次训练模型')} · {deviceLabel}</span>
      </div>
      <div className={styles.sessionLine}>
        <strong>第 {step} 步{typeof total === 'number' && ' / ' + total}</strong>
        {typeof total==='number' && <progress max={total} value={step} aria-label="训练进度"/>}
      </div>
      <div className={styles.actions}>
        {paused && <>
          <button className="primary" disabled={pending || opening} onClick={() => control('start')}><Play size={14}/>{gpuTraining ? '连续 GPU 训练' : '连续训练'}</button>
          <button disabled={pending || opening} onClick={() => advance(1)}><StepForward size={15}/>单步 (+1)</button>
          <button disabled={pending || opening} onClick={() => advance(10)}><FastForward size={15}/>快进 (+{typeof total==='number' ? Math.min(10,total-step) : 10})</button>
        </>}
        {running && <button className="primary" disabled={pending} onClick={() => control('pause')}><CirclePause size={15}/>暂停</button>}
        {(running || paused) && <button disabled={pending || opening} onClick={() => control('stop')}><CircleStop size={15}/>停止</button>}
        {!!step && !running && <button type="button" className={paused ? styles.infer : 'primary'} disabled={opening || pending} onClick={() => void inspectTrainedModel()}>
          {opening ? '正在打开推理…' : '用刚训练的模型去推理'}<ArrowRight size={15}/>
        </button>}
      </div>
      <div role="status" className={styles.muted}>{pending ? '正在等待训练后端…' : transport}</div>
    </section>}
    {!session && pending && <div role="status" className={styles.muted}>正在创建训练会话…</div>}
    {error && <div role="alert">{error}</div>}
    {session?.error && <div role="alert">{session.error}</div>}
    {pollError && <div role="alert">指标同步失败，正在重试。{pollError}</div>}
    <SectionPrincipleStrip guide={SECTION_GUIDES.training_live} illustration={trainingFlowArt} defaultOpen={!session} key={sessionId} />
    {session && step > 0 && <>
      <LiveMetricsChart key={session.session_id} session={session} />
      <CheckpointTimeMachine sessionId={session.session_id} steps={session.snapshotSteps} />
    </>}
  </div>;
}
