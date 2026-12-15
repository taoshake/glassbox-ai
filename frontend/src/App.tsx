import { lazy, Suspense, useEffect, useRef, useState, type FormEvent } from 'react';
import { Activity, ArrowRight, Boxes, ChevronDown, Cpu, GraduationCap, PanelLeftClose, PanelLeftOpen, Play, ScanLine, SlidersHorizontal, TextCursorInput } from 'lucide-react';
import { useAppStore } from './store/useAppStore';
import type { TraceSummary } from './types/api';
import { workbenches } from './workbenches/registry';
import { LessonHero } from './components/common/LessonHero';
import { ModelLearningNote, weightLabel } from './components/common/ModelLearningNote';

const examples = ['我爱数学', '春风吹又生', 'Hello AI!'];
const TrainingWorkbench = workbenches.find(item => item.id === 'backprop')!.component;
const FirstLesson = lazy(() => import('./components/intro/FirstLesson'));
const lessonPreference = 'glassbox_intro_v1';

function firstVisit() {
  try {
    return !document.cookie.split('; ').includes(lessonPreference + '=explore') &&
      localStorage.getItem(lessonPreference) !== 'explore';
  } catch { return true; }
}

function Brand() {
  return <div className="wordmark" aria-label="GlassBox AI"><img className="brand-mark" src={import.meta.env.BASE_URL + 'glassbox.svg'} width="36" height="36" alt="" /><span>GlassBox <b>AI</b></span></div>;
}

const railPreference='glassbox.navigation.compact';
function AppHeader({openLesson}: {openLesson: () => void}) {
  const { activeWorkbench, jumpToWorkbench, health, models, activeModelId, setModel } = useAppStore();
  const model = models.find(item => item.model_id === activeModelId);
  const advanced = workbenches.filter(item => item.id !== 'stepper' && item.id !== 'backprop');
  const currentTool = advanced.find(item => item.id === activeWorkbench);
  const [compact,setCompact]=useState(()=>{
    try {return localStorage.getItem(railPreference)==='true';}catch{return false;}
  });
  function toggleRail(){
    const next=!compact;
    setCompact(next);
    try {localStorage.setItem(railPreference,String(next));}catch{/* session only */}
  }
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
  return <header className="app-header studio" ref={header} data-folded={compact||undefined}>
    <div className="header-inner">
      <Brand/>
      <nav className="lesson-nav" aria-label="学习导航">
        <div className="rail-label" aria-hidden="true">学习路径</div>
        <button className="lesson-entry" onClick={openLesson} title="入门课" aria-label="入门课"><GraduationCap size={18}/><span>入门课</span></button>
        <button aria-current={activeWorkbench === 'stepper' ? 'page' : undefined} title="推理过程" aria-label="推理过程"
          onClick={() => jumpToWorkbench('stepper')}><ScanLine size={18} /><span>推理过程</span></button>
        <button aria-current={activeWorkbench === 'backprop' ? 'page' : undefined} title="训练过程" aria-label="训练过程"
          onClick={() => jumpToWorkbench('backprop')}><Activity size={18} /><span>训练过程</span></button>
        <div className="rail-label" aria-hidden="true">探索工具</div>
        {advanced.map(({id,name,icon:Icon})=><button type="button" key={id} className="rail-tool"
          aria-current={activeWorkbench===id?'page':undefined} title={name} aria-label={name} onClick={()=>jumpToWorkbench(id)}>
          <Icon size={18}/><span>{name.split(' & ')[0]}</span>
        </button>)}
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
      <button type="button" className="rail-trigger" aria-label={compact?'展开侧栏':'收起侧栏'}
        title={compact?'展开侧栏':'收起侧栏'} aria-expanded={!compact} onClick={toggleRail}>
        {compact?<PanelLeftOpen size={17}/>:<PanelLeftClose size={17}/>}<span>收起侧栏</span>
      </button>
      <details className="model-menu" name="header-popover">
        <summary title="模型与运行环境" aria-label="模型与运行环境"><Cpu size={17} />
          <span className="device-name"><small>当前模型 · {model?.device.startsWith('cuda')?'GPU':model?.device.toUpperCase()??'连接中'}</small>
            <span title={model?.name}>{model?.name.replace(/\s+\(seed=\d+\)$/,'') ?? '运行环境'}</span></span>
          <i data-online={!!health} aria-label={health ? '后端在线' : '等待连接'} /><ChevronDown size={13} /></summary>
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
  const greedy = trace.ops.find(op=>op.op_type==='sampling.temperature')?.attributes.do_sample===false;
  return <div className="trace-result" aria-label="本次推理结果">
    <div className="result-heading"><span>本次分词 <small>Token</small></span><small>{trace.tokens.length} 个词元</small></div>
    <div className="result-flow">
      <div className="context-tokens" tabIndex={0} aria-label="本次输入的词元，横向滚动可查看全部">
        {trace.tokens.map((token, index) => <span className="token-chip" key={index} title={`第 ${index+1} 个词元 · 编号 ${token.id}`}>
          <strong>{token.display}</strong><small>{token.id}</small>
        </span>)}
      </div>
      <ArrowRight size={18} className="result-arrow" aria-hidden="true" />
      <div className="sampled-token" title={`编号 ${next.sampled_token_id} · 候选概率 ${next.sampled_prob}`}>
        <small>下一个词元</small><strong>{next.sampled_token_text}</strong>
        <small>候选概率 {(next.sampled_prob * 100).toLocaleString('zh-CN', { maximumSignificantDigits: 4 })}%</small>
      </div>
    </div>
    <p className="token-explanation">每块下方的数字是查表编号。{greedy
      ? '本次直接取最高分。百分比表示模型分给它的概率。'
      : '本次按最终分布抽取。百分比表示这个候选在抽取时的概率，可能与筛选前的概率不同。'}</p>
  </div>;
}

function InferenceInput({ compact = false }: { compact?: boolean }) {
  const { promptText, addBos, recordedBos, activeTrace, loadingTrace, activeModelId, models, runForwardTrace } = useAppStore();
  const pendingOptions = recordedBos!==undefined && recordedBos!==addBos;
  const context = useRef<HTMLDetailsElement>(null);
  const settings = useRef<HTMLDetailsElement>(null);
  const next = activeTrace?.next_token;
  useEffect(() => {
    const collapse = () => {
      if (context.current) context.current.open = false;
      if (settings.current) settings.current.open = false;
    };
    window.addEventListener('glassbox:inspect-operation', collapse);
    return () => window.removeEventListener('glassbox:inspect-operation', collapse);
  }, []);
  function submit(event: FormEvent) {
    event.preventDefault();
    if (!loadingTrace && activeModelId && (promptText.length || addBos)) void runForwardTrace();
  }
  const form = <form className="inference-form" onSubmit={submit}>
    <div className="prompt-row"><input id="inference-text" aria-label="输入一句话" placeholder="输入一句话，观察模型如何续写" value={promptText}
      onChange={event => useAppStore.setState({ promptText: event.target.value })} />
      <button className="primary" disabled={loadingTrace || !activeModelId || (!promptText.length && !addBos)}>
        <Play size={14} />{loadingTrace ? '正在推理…' : '运行推理'}
      </button>
    </div>
    <details className="prompt-settings" ref={settings}><summary title="示例与输入选项" aria-label="示例与输入选项"><SlidersHorizontal size={16} /></summary>
      <div className="input-options">{examples.map(text => <button type="button" key={text} onClick={() => useAppStore.setState({ promptText: text })}>{text}</button>)}
        <label><input type="checkbox" checked={addBos} onChange={event => useAppStore.setState({ addBos: event.target.checked })} /> 添加起始词元 (BOS)</label>
      </div>
      <small>开启后，在句首插入一个特殊词元，原句中每个位置都会往后移一格。</small>
      {activeTrace && <small> 当前记录共 {activeTrace.total_ops} 步，追踪耗时 {activeTrace.timing_ms.toFixed(1)} 毫秒。</small>}
    </details>
  </form>;
  if (compact) return <details className="tool-context"><summary><TextCursorInput size={15}/>推理输入
    {activeTrace && <span>「{activeTrace.text}」</span>}<ChevronDown size={14}/></summary>{form}</details>;
  return <section className="lesson-intro" aria-labelledby="inference-title">
    <LessonHero chapter="inference" />
    <div className="inference-run">
      {form}
      {activeTrace && next ? <details className="run-context" ref={context} key={activeTrace.trace_id}>
        <summary title="查看词元编号与本次预测详情" aria-label="输入与结果">
          <span className="run-caption">分词</span>
          <span className="run-tokens" title={activeTrace.text}>
            {activeTrace.tokens.slice(0,5).map((token,i)=><span key={i}>{token.display}</span>)}
            {activeTrace.tokens.length > 5 && <small>+{activeTrace.tokens.length-5}</small>}
          </span>
          <ArrowRight size={16} aria-hidden="true" />
          <span className="run-caption">预测</span>
          <strong title={next.sampled_token_text}>{next.sampled_token_text}</strong>
          <small className="summary-prob" title="选中词元在最终分布中的概率">{(next.sampled_prob * 100).toLocaleString('zh-CN', {maximumSignificantDigits: 4})}%</small>
          <ChevronDown className="run-edit" size={15} />
        </summary>
        <TraceResult trace={activeTrace} />
      </details> : <div className="awaiting-trace" role="status">
        {loadingTrace ? '正在记录本次推理的词元和向量…' : '运行后，这里会显示分词和预测结果。'}
      </div>}
      {activeModelId && <ModelLearningNote state={activeTrace ?? models.find(item => item.model_id === activeModelId)} />}
      {activeTrace && (activeTrace.text !== promptText || pendingOptions) && <p className="trace-source">
        {pendingOptions?'起始词元设置已更改。':''}下方仍是上一次推理的结果，点「运行推理」应用新输入。
      </p>}
    </div>
  </section>;
}

export default function App() {
  const { activeWorkbench, bootstrap, activeModelId, error, runForwardTrace } = useAppStore();
  const [visitedTraining, setVisitedTraining] = useState(false);
  const [learning, setLearning] = useState(firstVisit);
  const [visitedLesson, setVisitedLesson] = useState(learning);
  function leaveLesson() {
    // Desktop launches on a new loopback port. A host cookie remembers only
    // the preference across those launches, never the input or model data.
    try { document.cookie = lessonPreference + '=explore; Path=/; Max-Age=31536000; SameSite=Strict'; } catch { /* In-memory mode. */ }
    try { localStorage.setItem(lessonPreference,'explore'); } catch { /* In-memory mode. */ }
    setLearning(false);
  }
  const training = activeWorkbench === 'backprop';
  const inference = activeWorkbench === 'stepper';
  useEffect(() => { void bootstrap(); }, [bootstrap]);
  useEffect(() => { if (training) setVisitedTraining(true); }, [training]);
  const Workbench = workbenches.find(item => item.id === activeWorkbench)!.component;
  useEffect(() => { window.scrollTo(0,0); },[activeWorkbench,learning]);
  return <div className="app" data-workspace={!learning||undefined}>
    {learning ? <header className="app-header">
      <div className="header-inner intro-top"><Brand/><span className="course-label">交互式 AI 课堂</span>
        <button onClick={leaveLesson}>直接探索<ArrowRight size={16}/></button>
      </div>
    </header> : <AppHeader openLesson={()=>{setVisitedLesson(true);setLearning(true);}}/>}
    {visitedLesson && <div hidden={!learning}>
      <Suspense fallback={<p className="page-frame" role="status">正在打开入门课…</p>}>
        <FirstLesson active={learning} leave={leaveLesson}/>
      </Suspense>
    </div>}
    <div hidden={learning} className={inference || training ? 'page-frame lesson-page' : 'page-frame tool-page'}
      data-course={inference ? 'inference' : training ? 'training' : undefined}>
      {error && <div className="app-error" role="alert">{error} <button onClick={() => void (activeModelId ? runForwardTrace() : bootstrap())}>重试</button></div>}
      {!learning && !training && (inference ? <InferenceInput /> : activeWorkbench !== 'models' && <InferenceInput compact />)}
      <Suspense fallback={<p className="workspace-loading" role="status">正在打开工作区…</p>}>
        {!learning && !training && <div className="workbench-frame"><Workbench /></div>}
        {(visitedTraining || training) && <div hidden={!training} className="training-frame"><TrainingWorkbench /></div>}
      </Suspense>
    </div>
  </div>;
}
