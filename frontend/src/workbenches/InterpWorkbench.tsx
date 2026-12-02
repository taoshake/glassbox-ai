import { AdvancedHeading } from '../components/common/AdvancedHeading';
import { SectionPrincipleStrip } from '../components/common/PrincipleCard';
import { SECTION_GUIDES } from '../content/principleGuides';
import interpPrismArt from '../assets/illustrations/interp-prism.jpg';
import { useId, useState, type KeyboardEvent } from 'react';
import { AudioLines, ChartNoAxesCombined, Grid2X2, Layers3 } from 'lucide-react';
import { ActivationPatchingPanel } from '../components/interp/ActivationPatchingPanel';
import { DlaPanel } from '../components/interp/DlaPanel';
import { LogitLensPanel } from '../components/interp/LogitLensPanel';
import { PrecisionLensPanel } from '../components/interp/PrecisionLensPanel';
import { styles } from '../components/interp/shared';
import { useAppStore } from '../store/useAppStore';

const labs = [
  { id: 'lens', guideKey: 'interp_lens', title: '逐层预测解码', english: 'Logit Lens', icon: Layers3, Panel: LogitLensPanel },
  { id: 'dla', guideKey: 'interp_dla', title: '直接 Logit 归因', english: 'Direct Logit Attribution', icon: AudioLines, Panel: DlaPanel },
  { id: 'patch', guideKey: 'interp_patch', title: '因果激活修补', english: 'Activation Patching', icon: Grid2X2, Panel: ActivationPatchingPanel },
  { id: 'precision', guideKey: 'interp_precision', title: '数值精度透镜', english: 'Precision Lens', icon: ChartNoAxesCombined, Panel: PrecisionLensPanel },
] as const;

export default function InterpWorkbench() {
  const modelId = useAppStore(state => state.activeModelId);
  const promptText = useAppStore(state => state.promptText);
  const addBos = useAppStore(state => state.addBos);
  const jumpToWorkbench = useAppStore(state => state.jumpToWorkbench);
  const [tab, setTab] = useState(0);
  const prefix = useId();

  function navigate(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    const destinations: Record<string, number> = {
      ArrowLeft: (index + labs.length - 1) % labs.length,
      ArrowRight: (index + 1) % labs.length,
      Home: 0,
      End: labs.length - 1,
    };
    const next = destinations[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setTab(next);
    document.getElementById(`${prefix}-tab-${labs[next].id}`)?.focus();
  }

  return <main className={styles.workbench}>
    <AdvancedHeading
      title="机械可解释性与精度透镜"
      subtitle="用逐层解码、直接归因、因果激活修补与量化对比四把科研透镜，看清答案是在哪一层、由谁算出来的。"
      illustration={interpPrismArt}
      icon={AudioLines}
    />
    <div className={styles.tabs} role="tablist" aria-label="可解释性实验">
      {labs.map(({ id, title, english, icon: Icon }, index) =>
        <button key={id} type="button" role="tab" id={`${prefix}-tab-${id}`}
          aria-selected={tab === index} aria-controls={`${prefix}-panel-${id}`}
          tabIndex={tab === index ? 0 : -1} onClick={() => setTab(index)}
          onKeyDown={event => navigate(event, index)}>
          <Icon size={19} aria-hidden="true" /><span>{title}<small lang="en">{english}</small></span>
        </button>
      )}
    </div>
    {labs.map(({ id, guideKey, Panel }, index) =>
      <div role="tabpanel" key={id} id={`${prefix}-panel-${id}`} aria-labelledby={`${prefix}-tab-${id}`}
        hidden={index !== tab}>
        <SectionPrincipleStrip guide={SECTION_GUIDES[guideKey]} defaultOpen />
        {modelId
          ? <Panel key={JSON.stringify([modelId, promptText, addBos])} modelId={modelId} promptText={promptText} addBos={addBos} />
          : <div className={styles.section}>
            <p>请选择已加载的模型，或在模型中心加载模型后运行实验。</p>
            <button type="button" onClick={() => jumpToWorkbench('models')}>打开模型中心</button>
          </div>}
      </div>
    )}
  </main>;
}
