import { Suspense, useEffect, useRef, useState, type FormEvent } from 'react';
import { Activity, ArrowRight, Boxes, ChevronDown, Cpu, FlaskConical, Play, ScanLine, SlidersHorizontal } from 'lucide-react';
import { useAppStore } from './store/useAppStore';
import type { TraceSummary } from './types/api';
import { workbenches } from './workbenches/registry';
import { LessonHero } from './components/common/LessonHero';
import { ModelLearningNote, weightLabel } from './components/common/ModelLearningNote';

const examples = ['我爱数学', '春风吹又生', 'Hello AI!'];
const TrainingWorkbench = workbenches.find(item => item.id === 'backprop')!.component;

function AppHeader() {
  const { activeWorkbench, jumpToWorkbench, health, models, activeModelId, setModel } = useAppStore();
  const model = models.find(item => item.model_id === activeModelId);
  const advanced = workbenches.filter(item => item.id !== 'stepper' && item.id !== 'backprop');
  const currentTool = advanced.find(item => item.id === activeWorkbench);
  const header = useRef<HTMLElement>(null);
  useEffect(() => {
    function dismiss(event: PointerEvent | KeyboardEvent) {
      const popup = header.current?.querySelector<HTMLDetailsElement>('details[open]');
      if (!popup) return;
      if (event instanceof KeyboardEvent) {
        if (event.key !== 'Escape') return;
        popup.querySelector('summary')?.focus();
      } else if (event.target instanceof Node && popup.contains(event.target)) return;
      popup.open = false;
    }
    document.addEventListener('pointerdown', dismiss);
    document.addEventListener('keydown', dismiss);
    return () => {
      document.removeEventListener('pointerdown', dismiss);
      document.removeEventListener('keydown', dismiss);
    };
  }, []);
  return <header className="app-header" ref={header}>
    <div className="header-inner">
      <div className="wordmark" aria-label="GlassBox AI"><img className="brand-mark" src={import.meta.env.BASE_URL + 'glassbox.svg'} width="36" height="36" alt="" />GlassBox <b>AI</b></div>
      <nav className="lesson-nav" aria-label="学习导航">
        <button aria-current={activeWorkbench === 'stepper' ? 'page' : undefined} onClick={() => jumpToWorkbench('stepper')}><ScanLine size={16} />推理过程</button>
        <button aria-current={activeWorkbench === 'backprop' ? 'page' : undefined} onClick={() => jumpToWorkbench('backprop')}><Activity size={16} />训练过程</button>
        <details className="nav-tools" name="header-popover">
          <summary className={currentTool ? 'selected' : ''}><Boxes size={16} /><span>探索工具</span>{currentTool && <span className="tool-current">· {currentTool.name.split(' & ')[0]}</span>}<ChevronDown size={13} /></summary>
          <div className="popup tool-menu">
            {advanced.map(({ id, name, icon: Icon }) => <button key={id} aria-current={activeWorkbench === id ? 'page' : undefined}
              onClick={event => { event.currentTarget.closest('details')!.open = false; jumpToWorkbench(id); }}>
              <Icon size={16} />{name}
            </button>)}
          </div>
        </details>
      </nav>
      <details className="model-menu" name="header-popover">
        <summary title="模型与运行环境"><Cpu size={16} /><span>{model?.name ?? '运行环境'}</span><i data-online={!!health} aria-label={health ? '后端在线' : '等待连接'} /><ChevronDown size={13} /></summary>
        <div className="popup model-options">
          <label>当前模型<select value={activeModelId ?? ''} disabled={!models.length} onChange={event => setModel(event.target.value)}>
            {!models.length && <option value="">等待加载模型</option>}
            {models.map(item => <option key={item.model_id} value={item.model_id}>{item.name}</option>)}
          </select></label>
          <p>{health ? `后端在线 · v${health.version}` : '正在等待后端连接'}</p>
          {model && <p>权重状态　{weightLabel(model)}</p>}
          {model && <p>运行设备　{model.device.startsWith('cuda') ? health?.gpu_name ?? model.device : model.device.toUpperCase()}</p>}
          <button onClick={event => { event.currentTarget.closest('details')!.open = false; jumpToWorkbench('models'); }}>管理模型与权重 <ArrowRight size={14} /></button>
        </div>
      </details>
    </div>
  </header>;
}

function TraceResult({ trace }: { trace: TraceSummary }) {
  const next = trace.next_token;
  return <div className="trace-result" aria-label="本次推理结果">
    <div className="result-heading"><span>本次分词 <small>Token</small></span><small>{trace.tokens.length} 个词元</small></div>
    <div className="result-flow">
      <div className="context-tokens" tabIndex={0} aria-label="本次输入的词元，横向滚动可查看全部">
        {trace.tokens.map((token, index) => <span className="token-chip" key={index} title={`位置 ${index} · 词元编号 ${token.id}`}>
          <strong>{token.display}</strong><small>{token.id}</small>
        </span>)}
      </div>
      <ArrowRight size={18} className="result-arrow" aria-hidden="true" />
      <div className="sampled-token" title={`编号 ${next.sampled_token_id} · 采样概率 ${next.sampled_prob}`}>
        <small>下一个词元</small><strong>{next.sampled_token_text}</strong>
        <small>采样概率 {(next.sampled_prob * 100).toLocaleString('zh-CN', { maximumSignificantDigits: 3 })}%</small>
      </div>
    </div>
    <p className="token-explanation">一个词元可以包含几个汉字。这里的百分比是这个词元在本次选择分布中的概率。</p>
  </div>;
}

function InferenceInput({ compact = false }: { compact?: boolean }) {
  const { promptText, addBos, activeTrace, loadingTrace, activeModelId, models, runForwardTrace } = useAppStore();
  const context = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const collapse = () => { if (context.current) context.current.open = false; };
    window.addEventListener('glassbox:inspect-operation', collapse);
    return () => window.removeEventListener('glassbox:inspect-operation', collapse);
  }, []);
  function submit(event: FormEvent) {
    event.preventDefault();
    if (!loadingTrace && activeModelId && (promptText.length || addBos)) void runForwardTrace();
  }
  const form = <form className="inference-form" onSubmit={submit}>
    <label htmlFor="inference-text">输入一句话</label>
    <div className="prompt-row"><input id="inference-text" value={promptText}
      onChange={event => useAppStore.setState({ promptText: event.target.value })} />
      <button className="primary" disabled={loadingTrace || !activeModelId || (!promptText.length && !addBos)}>
        <Play size={14} />{loadingTrace ? '正在推理…' : '运行推理'}
      </button>
    </div>
    <details className="prompt-settings"><summary><SlidersHorizontal size={13} />示例与输入选项</summary>
      <div className="input-options">{examples.map(text => <button type="button" key={text} onClick={() => useAppStore.setState({ promptText: text })}>{text}</button>)}
        <label><input type="checkbox" checked={addBos} onChange={event => useAppStore.setState({ addBos: event.target.checked })} /> 添加起始词元 (BOS)</label>
      </div>
      {activeTrace && <small>当前记录共 {activeTrace.total_ops} 步，追踪耗时 {activeTrace.timing_ms.toFixed(1)} 毫秒。</small>}
    </details>
  </form>;
  if (compact) return <details className="tool-context"><summary>推理输入{activeTrace && <span>当前记录来自「{activeTrace.text}」</span>}</summary>{form}</details>;
  return <section className="lesson-intro" aria-labelledby="inference-title">
    <LessonHero chapter="inference" />
    <details className="run-context" ref={context} key={activeTrace ? 'recorded' : 'waiting'} open={!activeTrace || undefined}>
      <summary>
        <span className="run-caption"><FlaskConical size={15} />本次推理</span>
        {activeTrace && <span className="run-pair">
          <span title={activeTrace.text}>{activeTrace.text || '起始词元'}</span><ArrowRight size={14} aria-hidden="true" />
          <strong title={activeTrace.next_token.sampled_token_text}>{activeTrace.next_token.sampled_token_text}</strong>
          <small className="summary-prob" title="本次选中词元的概率">({(activeTrace.next_token.sampled_prob * 100).toLocaleString('zh-CN', {maximumSignificantDigits: 3})}%)</small>
        </span>}
        <span className="run-edit">输入与结果 <ChevronDown size={14} /></span>
      </summary>
      <div className="inference-run">{form}
        {activeTrace ? <TraceResult trace={activeTrace} /> : <div className="awaiting-trace" role="status">
          <span>{loadingTrace ? '正在记录本次推理的词元和向量…' : '运行后，这里会显示分词和预测结果。'}</span>
        </div>}
      </div>
    </details>
    {activeModelId && <ModelLearningNote state={activeTrace ?? models.find(item => item.model_id === activeModelId)} />}
    {activeTrace && activeTrace.text !== promptText && <p className="trace-source">下方展示「{activeTrace.text}」的记录。运行推理后可查看新输入的结果。</p>}
  </section>;
}

export default function App() {
  const { activeWorkbench, bootstrap, activeModelId, error, runForwardTrace } = useAppStore();
  const [visitedTraining, setVisitedTraining] = useState(false);
  const training = activeWorkbench === 'backprop';
  const inference = activeWorkbench === 'stepper';
  useEffect(() => { void bootstrap(); }, [bootstrap]);
  useEffect(() => { if (training) setVisitedTraining(true); }, [training]);
  const Workbench = workbenches.find(item => item.id === activeWorkbench)!.component;
  return <div className="app">
    <AppHeader />
    <div className={inference || training ? 'page-frame lesson-page' : 'page-frame tool-page'}
      data-course={inference ? 'inference' : training ? 'training' : undefined}>
      {error && <div className="app-error" role="alert">{error} <button onClick={() => void (activeModelId ? runForwardTrace() : bootstrap())}>重试</button></div>}
      {!training && (inference ? <InferenceInput /> : activeWorkbench !== 'models' && <InferenceInput compact />)}
      <Suspense fallback={<p className="workspace-loading" role="status">正在打开工作区…</p>}>
        {!training && <div className="workbench-frame"><Workbench /></div>}
        {(visitedTraining || training) && <div hidden={!training} className="training-frame"><TrainingWorkbench /></div>}
      </Suspense>
    </div>
  </div>;
}
